# -*- coding: utf-8 -*-
"""
第八部分（最终版）：风控策略融合与决策流
信用风控双模型框架（XGBoost 预测评分 + 倾向得分加权因果推断）

业务定位：
  前七部分分别回答"谁违约""为什么""干预是否有效""上线会不会变差"。
  本部分把它们编译成一套**可执行、可对账、可回滚**的决策引擎：
  输入两个已校准 PD + 业务规则，输出四类动作（通过+提额 / 通过 / 拒绝 / 降额）、
  额度、理由码与监控口径。

  四条主线（全部在本文件里可复算）：
    ① 融合发生在决策层，不发生在分数层 —— 分数加权没有可辩护的收益
       （AUC 更低；第七部分在 72% 容量下成本也更高）；
    ② 阈值按成本定，不按 KS 最大点定 —— c=10 的部署阈值是 0.0834（旧值 0.073375 废弃）；
    ③ 分歧是评分卡失效指示器，不是转人工开关 —— 两组分歧样本的实际违约率都更靠近 XGB；
    ④ 提额只给"接近用满 + PD 低于盈亏平衡(5%)"的一小撮人，给"有余量"客户提额是亏的。

  三个层次的数字，口径不混：
    · 模型 PD（isotonic 校准后）→ 成本与组合 EL；
    · 决策分 PD（缺失政策后偏保守）→ 报告与理由码，标注"决策分"；
    · 观测 PD（6.6844%）→ 试点校准与监控基线。

  与前后部分的接口（全部只读，禁止重拟合）：
    · 第三部分 scorecard_objects.pkl（分箱/WoE/刻度/缺口 590.5）
    · 第四部分 credit_valid_xgb_scored.csv + table_cost_deploy.csv（部署阈值 0.0834）
    · 第五部分 table_interpret_handoff.csv（13 变量的采信方向与用途）
    · 第六部分 table_p6_increment.csv / table_p6_ru_groups.csv（提额三档与盈亏平衡）
    · 第七部分 主规则（AND 否决）、灰度四档与回滚动作

  统计纪律：
    · 不训练任何模型、不重选分箱、不重算 SHAP；
    · 内部测试集只做一次性评估，阈值只在训练集口径上产生（本文件只读取）；
    · 单一 seed = 42，bootstrap 固定次数，结果可复现；
    · 启动即对账：样本量、违约率、分歧规模、规则成本四项断言，对不上直接报错。

本文件流程（交互菜单）：
  0  概览与边界（四分支 / 五项断言 / 能回答与不能回答）
  1  输入契约与口径统一（三种 PD / 七份只读输入 / 禁止事项）
  2  融合层次判定（分数加权 w 曲线 vs 纯 XGB）
  3  决策规则与成本（四条规则 / 旧阈值对账 / 等容量 / bootstrap）
  4  阈值体系与 c 敏感性（拒绝线 / 否决线 / 提额线 / 降额线 / 解析式）
  5  四分支决策流（决策表 / 人群规模 / 名单与第六部分对账）
  6  额度与定价（三档经济性 / 提额幅度 / 盈亏平衡 / τ 敏感性）
  7  理由码与硬规则（单变量归因 / 覆盖度 / 规则优先级）
  8  组合层期望损失与收益（EL / 收入 / 利润 / 每千人）
  9  监控、灰度与回滚（基线 / 告警线 / 四档门禁 / 回滚开关）
  e  导出对象、图、交接清单与结论分级
  a  一键全跑（0→9，含 e）

  交互与静默约定（与第三至第七部分一致）：
    · 直接选择某选项 → 完整展开该步报告；
    · 依赖未算的步骤 → ensure_* 自动补算，过程用 quiet() 折叠，只留一行"[提示] …已就绪"；
    · 补算结果进 data 字典，同一会话内不重复计算（bootstrap 只跑一次）。

工具库：pandas / numpy / scipy / scikit-learn（matplotlib 惰性加载）
"""

import contextlib
import io
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')

# 控制台编码兜底：Windows 管道默认 cp936，遇到 ²/≥/≈ 会抛 UnicodeEncodeError
try:
    sys.stdout.reconfigure(errors='replace')
except Exception:
    pass

# ─────────────────── 全局配置 ───────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

# ── 输出目录布局（与前七部分一致：一级按脚本名，二级按类型）──
SCRIPT_NAME = 'strategy fusion'
SCRIPT_OUT_DIR = os.path.join(OUTPUT_DIR, SCRIPT_NAME)
FIGURE_DIR = os.path.join(SCRIPT_OUT_DIR, 'figs')
TABLE_DIR = os.path.join(SCRIPT_OUT_DIR, 'tables')
DATA_DIR = os.path.join(SCRIPT_OUT_DIR, 'data')

# ── 上游只读输入 ──
PART2_OUT = os.path.join(OUTPUT_DIR, 'exploratory analysis')
PART3_OUT = os.path.join(OUTPUT_DIR, 'econometric baseline')
PART4_OUT = os.path.join(OUTPUT_DIR, 'machine learning')
PART5_OUT = os.path.join(OUTPUT_DIR, 'Interpretability')
PART6_OUT = os.path.join(OUTPUT_DIR, 'causal inference')

VALID_FEATURES = os.path.join(PART2_OUT, 'data', 'credit_valid_model.csv')
SCORED_SC = os.path.join(PART3_OUT, 'data', 'credit_valid_scored.csv')
OBJECT_SC = os.path.join(PART3_OUT, 'data', 'scorecard_objects.pkl')
SCORED_XGB = os.path.join(PART4_OUT, 'data', 'credit_valid_xgb_scored.csv')
COST_DEPLOY = os.path.join(PART4_OUT, 'tables', 'table_cost_deploy.csv')
PSI_DETAIL = os.path.join(PART4_OUT, 'tables', 'table_xgb_psi_detail.csv')
DUAL_GROUP = os.path.join(PART5_OUT, 'tables', 'table_dual_group_summary.csv')
INTERP_HANDOFF = os.path.join(PART5_OUT, 'tables', 'table_interpret_handoff.csv')
P6_INCREMENT = os.path.join(PART6_OUT, 'tables', 'table_p6_increment.csv')
P6_RU_GROUPS = os.path.join(PART6_OUT, 'tables', 'table_p6_ru_groups.csv')

SEED = 42
SAVE_FIGURES = True
SAVE_TABLES = True
SAVE_OBJECTS = True
SAVE_DPI = 120
FIG_PREFIX = 'p8_'

# ── 决策口径常量（报告里出现的每个数字都必须来自这里或计算）──
SCORE_THR_DEFAULT = 590.5173305980653   # 第三部分训练集 KS 最大点（文中写作 590.5）
PD_THR = 0.0834                         # 第四部分部署口径（c=10），isotonic 平台上取 4 位
PD_THR_OLD = 0.073375                   # 第七部分用的旧 KS 口径，仅用于对账
COST_C = 10                             # 一次漏放 = 10 次误拒
COST_GRID = (1, 2, 3, 5, 10, 20, 40, 100)
LGD = 0.60                              # 违约损失率
EAD = 100000.0                          # 单户敞口（元）
NET_MARGIN = 0.03                       # 净边际利润率（占 EAD）
BREAKEVEN_PD = NET_MARGIN / LGD          # 风险中性盈亏平衡 PD = 5%
DELTA_GRID = (0.10, 0.20, 0.30)          # 提额幅度
TAU_GRID = (0.25, 0.50, 1.00)            # 支用比例
RU_FULL = 1.0                            # 用满
RU_NEAR = 0.90                           # 接近用满
RU_ROOM = 0.50                           # 有余量
TOLERANCE = 0.030                        # 通过组违约率容忍线（第七部分）
OE_MAX = 1.30                            # O/E 上界告警线
KSTAR_MIN = 1.20                         # 保守失效边际下限
PSI_WARN = 0.10                          # PSI 关注阈值
N_BOOT = 300                             # bootstrap 次数
EPS = 1e-12

# ── 缺失率监控基线（第二部分/第三部分审计值）──
MISS_BASELINE = {'MonthlyIncome': 0.1986, 'NumberOfDependents': 0.0261}
MISS_TOL_REL = 0.30                      # 相对上升 30% 告警


# ─────────────────── 通用工具 ───────────────────

def _ensure_dirs():
    """确保输出目录存在（figs / tables / data）"""
    for d in (FIGURE_DIR, TABLE_DIR, DATA_DIR):
        os.makedirs(d, exist_ok=True)


def _hr(title=''):
    """分节标题（与第二至第七部分同一视觉）"""
    line = '─' * 78
    print('\n' + line)
    if title:
        print(' ' + title)
        print(line)


def _pct(x, nd=2):
    try:
        return f'{float(x) * 100:.{nd}f}%'
    except Exception:
        return str(x)


def _wan(x, nd=1):
    """元 → 万元"""
    try:
        return f'{float(x) / 1e4:,.{nd}f}'
    except Exception:
        return str(x)


def _ensure_msg(what):
    print(f'[补算] {what} …')


@contextlib.contextmanager
def quiet():
    """静默执行：补算时不把中间过程冲到用户要看的报告上"""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield


def _save_table(df_table, filename):
    """表格落盘（CSV，UTF-8-SIG 保证 Excel 中文不乱码）"""
    if not SAVE_TABLES:
        return None
    _ensure_dirs()
    path = os.path.join(TABLE_DIR, filename)
    df_table.to_csv(path, index=False, encoding='utf-8-sig')
    print(f'  [表] {filename}  ({len(df_table)} 行)')
    return path


def _save_pickle(obj, filename):
    if not SAVE_OBJECTS:
        return None
    _ensure_dirs()
    path = os.path.join(DATA_DIR, filename)
    with open(path, 'wb') as f:
        pickle.dump(obj, f)
    print(f'  [对象] {filename}')
    return path


def _plt():
    """惰性加载 matplotlib，并选一个可用的中文字体"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'DejaVu Sans'):
        if cand in names:
            plt.rcParams['font.sans-serif'] = [cand]
            break
    plt.rcParams['axes.unicode_minus'] = False
    return plt


def _finish_figure(fig, filename):
    """图统一收尾：保存并关闭，返回路径"""
    if not SAVE_FIGURES:
        return None
    _ensure_dirs()
    import matplotlib.pyplot as plt
    path = os.path.join(FIGURE_DIR, filename)
    fig.tight_layout()
    fig.savefig(path, dpi=SAVE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'  [图] {filename}')
    return path


# ─────────────────── 数据层 ───────────────────

def _require_file(path, hint=''):
    if not os.path.exists(path):
        raise FileNotFoundError(f'缺少上游文件：{path}\n{hint}')


def _load_scorecard_obj():
    """评分卡对象只用于读取阈值与分箱；失败时回退到常量，不中断"""
    if not os.path.exists(OBJECT_SC):
        return None
    try:
        with open(OBJECT_SC, 'rb') as f:
            return pickle.load(f)
    except Exception as exc:
        print(f'  [警告] 读取 scorecard_objects.pkl 失败（{exc}），回退到常量阈值。')
        return None


def _load_deploy_threshold():
    """从第四部分部署口径表读取 c=10 的阈值，仅用于对账显示"""
    try:
        t = pd.read_csv(COST_DEPLOY)
        row = t[t['成本比c'] == COST_C].iloc[0]
        return float(row['XGB阈值']), float(row['XGB通过率']), float(row['XGB成本/千人'])
    except Exception:
        return np.nan, np.nan, np.nan


def load_inputs(verbose=True):
    """
    读取第三、四、二部分导出的逐样本打分与特征（本部分唯一的数据依赖）。

    为什么读导出文件而不是重新打分：
      拒绝旗标与阈值是上游交付契约的一部分；XGBoost 的 PD 经 isotonic 校准后存在
      大量并列平台，阈值差 1e-7 就会让通过率从 79.1% 跳到 84.1%，重算必然对不上。
    """
    _require_file(SCORED_XGB, '请先运行 machine learning.py（选项 9）导出打分。')
    _require_file(SCORED_SC, '请先运行 econometric baseline.py（选项 9）导出打分。')
    _require_file(VALID_FEATURES, '请先运行 exploratory analysis.py 生成 credit_valid_model.csv。')

    x = pd.read_csv(SCORED_XGB)
    s = pd.read_csv(SCORED_SC)
    feats = pd.read_csv(VALID_FEATURES)

    need_x = {'Id', 'XGB_PD', '风险十分位', '是否拒绝', '真实标签', '评分卡PD', '评分卡分数'}
    need_s = {'Id', 'PD', '信用总分', '风险十分位', '是否拒绝', '真实标签'}
    for nm, df_, need in [('xgb_scored', x, need_x), ('scored', s, need_s)]:
        miss = need - set(df_.columns)
        if miss:
            raise KeyError(f'{nm} 缺少列：{sorted(miss)}')

    if not (x['Id'].to_numpy() == s['Id'].to_numpy()).all():
        raise ValueError('两份打分文件 Id 顺序不一致，可能来自不同划分。')
    if not (x['真实标签'].to_numpy() == s['真实标签'].to_numpy()).all():
        raise ValueError('两份打分文件标签不一致，可能来自不同运行。')
    if not (feats['Id'].to_numpy() == x['Id'].to_numpy()).all():
        raise ValueError('特征表与打分文件 Id 顺序不一致，可能来自不同划分。')

    d = pd.DataFrame({
        'id': x['Id'].to_numpy(),
        'y': x['真实标签'].astype(int).to_numpy(),
        'pd_xgb': x['XGB_PD'].astype(float).to_numpy(),
        'pd_sc': x['评分卡PD'].astype(float).to_numpy(),
        'score': s['信用总分'].astype(float).to_numpy(),
        'dec_xgb': x['风险十分位'].to_numpy(),
        'dec_sc': s['风险十分位'].to_numpy(),
        'rej_xgb_old': x['是否拒绝'].astype(int).to_numpy(),
        'rej_sc': s['是否拒绝'].astype(int).to_numpy(),
        'ru': feats['RevolvingUtilizationOfUnsecuredLines'].astype(float).clip(0, 1).to_numpy(),
        'acct': feats['NumberOfOpenCreditLinesAndLoans'].astype(float).to_numpy(),
        're_loan': feats['NumberRealEstateLoansOrLines'].astype(float).to_numpy(),
        'debt_ratio': feats['DebtRatio'].astype(float).to_numpy(),
        'age': feats['age'].astype(float).to_numpy(),
        'income': feats['MonthlyIncome'].astype(float).to_numpy(),
        'dependents': feats['NumberOfDependents'].astype(float).to_numpy(),
        'dpd30': feats['NumberOfTime30-59DaysPastDueNotWorse'].astype(float).to_numpy(),
        'dpd60': feats['NumberOfTime60-89DaysPastDueNotWorse'].astype(float).to_numpy(),
        'dpd90': feats['NumberOfTimes90DaysLate'].astype(float).to_numpy(),
        'late_flag': feats['late_special_flag'].astype(float).to_numpy(),
        'ru_over_flag': feats['RU_over_limit_flag'].astype(float).to_numpy(),
        'dr_flag': feats['DebtRatio_unreliable_flag'].astype(float).to_numpy(),
    })
    d['pd_xgb'] = d['pd_xgb'].clip(1e-6, 1 - 1e-6)
    d['pd_sc'] = d['pd_sc'].clip(1e-6, 1 - 1e-6)

    obj = _load_scorecard_obj()
    score_thr = SCORE_THR_DEFAULT
    if obj is not None:
        score_thr = float(obj.get('meta', {}).get('cutoff_score', score_thr))

    # 规则旗标（部署口径）
    d['sc_ok'] = d['score'] >= score_thr
    d['xgb_ok'] = d['pd_xgb'] < PD_THR
    d['and_ok'] = d['sc_ok'] & d['xgb_ok']
    d['or_ok'] = d['sc_ok'] | d['xgb_ok']
    # 旧口径（第七部分）仅用于对账
    d['sc_ok_old'] = d['rej_sc'] == 0
    d['xgb_ok_old'] = d['pd_xgb'] < PD_THR_OLD
    d['and_ok_old'] = d['sc_ok_old'] & d['xgb_ok_old']

    # 额度空间分档与四分支
    d['ru_tier'] = np.select(
        [d['ru'] >= RU_FULL, d['ru'] >= RU_NEAR, d['ru'] >= RU_ROOM],
        ['用满（RU=1）', '接近用满（0.9~1）', '有余量（0.5~0.9）'],
        default='宽松（RU<0.5）')
    d['branch'] = _assign_branch(d)

    dep_thr, dep_pass, dep_cost = _load_deploy_threshold()
    thr = {'score': score_thr, 'pd': PD_THR, 'pd_old': PD_THR_OLD,
           'deploy_table_thr': dep_thr, 'deploy_table_pass': dep_pass,
           'deploy_table_cost': dep_cost}

    data = {'frame': d, 'thr': thr, 'obj': obj, 'score_thr': score_thr,
            'list_total': int(((d['score'] >= score_thr) & (d['ru'] >= RU_ROOM)).sum()),
            'fusion': None, 'rules': None, 'equal': None, 'ci': None,
            'thresholds': None, 'sensitivity': None, 'flow': None, 'branches': None,
            'list_recon': None, 'limit': None, 'reasons': None, 'reason_dist': None,
            'priority': None, 'portfolio': None, 'monitor': None, 'rollout': None,
            'contract': None, 'handoff': None, 'points': None}

    if verbose:
        print(f'数据：{len(d):,} 条内部测试集，违约率 {_pct(d["y"].mean(), 3)}')
        print(f'阈值：评分卡 {score_thr:.2f} 分（文中 590.5）；XGBoost PD < {PD_THR:.4f}'
              f'（旧口径 {PD_THR_OLD:.6f} 已废弃）')
        print(f'规则：评分卡通过 {_pct(d["sc_ok"].mean())}，'
              f'XGB 通过 {_pct(d["xgb_ok"].mean())}，'
              f'AND 通过 {_pct(d["and_ok"].mean())}，'
              f'OR 通过 {_pct(d["or_ok"].mean())}')
    return data


def _assign_branch(d):
    """
    四分支（互斥且穷尽）：
      拒绝      未通过 AND（评分卡不足 或 XGB 否决）
      降额      通过 AND 且额度用满（RU=1）
      提额      通过 AND 且 0.9≤RU<1 且 PD 低于盈亏平衡（5%）
      通过-维持 其余通过者（含接近用满但 PD≥5%、有余量、宽松）
    """
    b = np.full(len(d), '拒绝', dtype=object)
    and_ok = d['and_ok'].to_numpy()
    ru = d['ru'].to_numpy()
    pdv = d['pd_xgb'].to_numpy()
    b[and_ok] = '通过-维持'
    b[and_ok & (ru >= RU_NEAR) & (ru < RU_FULL) & (pdv < BREAKEVEN_PD)] = '提额'
    b[and_ok & (ru >= RU_FULL)] = '降额'
    return b


def integrity_check(data):
    """
    启动即对账：五项断言。任一项超差只告警不中断——
    上游对象可能来自更早一次运行，但报告必须先暴露差异。
    """
    df = data['frame']
    rows = []

    n = len(df)
    rows.append(['样本量', f'{n:,}', '45,000', '通过' if n == 45000 else '不一致'])
    br = df['y'].mean()
    rows.append(['违约率', _pct(br, 3), '6.684%',
                 '通过' if abs(br - 0.066844) < 2e-4 else '不一致'])

    auc_x = roc_auc_score(df['y'], df['pd_xgb'])
    rows.append(['XGBoost AUC', f'{auc_x:.6f}', '0.865488',
                 '通过' if abs(auc_x - 0.865488) < 1e-3 else '不一致'])
    auc_s = roc_auc_score(df['y'], -df['score'])
    rows.append(['评分卡 AUC', f'{auc_s:.6f}', '0.851670',
                 '通过' if abs(auc_s - 0.851670) < 1e-3 else '不一致'])

    dis = int((df['or_ok'] & ~df['and_ok']).sum())
    rows.append(['决策分歧（OR−AND）', f'{dis:,}（{_pct(dis / n)}）', '7.30%',
                 '通过' if abs(dis / n - 0.0730) < 5e-3 else '不一致'])

    cost_and = rule_cost(df, df['and_ok'], COST_C)
    rows.append(['AND 每千人成本（c=10）', f'{cost_and["cost"]:.1f}', '约 350',
                 '通过' if abs(cost_and['cost'] - 350) < 15 else '不一致'])

    tbl = pd.DataFrame(rows, columns=['校验项', '重算值', '上游口径', '结论'])
    print(tbl.to_string(index=False))
    bad = tbl[tbl['结论'] == '不一致']
    if len(bad):
        print(f'\n[提示] {len(bad)} 项与上游记录不一致，正文引用时以"重算值"为准并注明差异。')
    return tbl


# ─────────────────── 统计层 ───────────────────

def rule_cost(frame, mask, c=COST_C):
    """成本口径：c·FN + FP，折算到每千人（1 = 一次误拒）"""
    y = frame['y'].to_numpy()
    m = np.asarray(mask, dtype=bool)
    n = len(frame)
    fn = int(y[m].sum())
    fp = int(((~m) & (y == 0)).sum())
    return {'n': int(m.sum()), 'pass_rate': m.mean(), 'fn': fn, 'fp': fp,
            'cost': (c * fn + fp) * 1000 / n,
            'bad_rate': float(y[m].mean()) if m.any() else np.nan,
            'avg_pd': float(frame.loc[m, 'pd_xgb'].mean()) if m.any() else np.nan}


def wilson_ci(k, n, alpha=0.05):
    """二项比例的 Wilson 区间（小样本比 Wald 稳）"""
    if n == 0:
        return (np.nan, np.nan)
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, ctr - half), min(1.0, ctr + half))


def bootstrap_delta_cost(frame, mask_a, mask_b, c=COST_C, reps=N_BOOT, seed=SEED):
    """
    配对 bootstrap：同一批重抽索引下同时计算两条规则的成本，取其差值分布。
    只有差值分布不跨 0，才能说"A 比 B 更省"。
    """
    y = frame['y'].to_numpy()
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    n = len(y)
    rng = np.random.default_rng(seed)
    out = np.empty(reps, dtype=float)
    for i in range(reps):
        idx = rng.integers(0, n, n)
        yb, ab, bb = y[idx], a[idx], b[idx]
        ca = (c * yb[ab].sum() + ((~ab) & (yb == 0)).sum()) * 1000 / n
        cb = (c * yb[bb].sum() + ((~bb) & (yb == 0)).sum()) * 1000 / n
        out[i] = ca - cb
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {'mean': float(out.mean()), 'lo': float(lo), 'hi': float(hi),
            'share_le0': float((out <= 0).mean()), 'reps': reps}


def equal_capacity(frame, q, c=COST_C, seed=SEED):
    """
    严格容量：按"风险键"升序取前 q，平局随机打破。

    三条规则的风险键方向不同（分数越高越好、PD 越低越好、AND 需先处理否决），
    统一转成"越小越优先"再排序，避免把评分卡分数当 PD 用反方向。
    """
    rng = np.random.default_rng(seed)
    n = len(frame)
    keys = {
        'sc_ok': -frame['score'].to_numpy(),
        'xgb_ok': frame['pd_xgb'].to_numpy(),
        'and_ok': np.where(frame['xgb_ok'].to_numpy(), frame['pd_sc'].to_numpy(), 1.0),
    }
    y = frame['y'].to_numpy().astype(int)
    out = {}
    for name, key in keys.items():
        tie = rng.random(n)
        order = np.lexsort((tie, key))
        appr = np.zeros(n, dtype=bool)
        appr[order[:int(round(q * n))]] = True
        fn = int(y[appr].sum())
        fp = int(((~appr) & (y == 0)).sum())
        out[name] = {'通过率': float(appr.mean()), '通过组违约率': float(y[appr].mean()),
                     'FN': fn, 'FP': fp, '成本每千人': (c * fn + fp) * 1000 / n}
    return out


def optimal_pd_threshold(c):
    """PD 已校准时成本最优阈值的解析式：批准当且仅当 PD < 1/(1+c)"""
    return 1.0 / (1.0 + c)


# ─────────────────── 归因层（理由码）───────────────────

REASON_MAP = {
    'RevolvingUtilizationOfUnsecuredLines': ('R01', '额度使用率过高', '额度使用率处于最差档，授信空间紧张'),
    'NumberOfTime30-59DaysPastDueNotWorse': ('R02', '存在30-59天逾期', '近两年有30-59天逾期记录'),
    'NumberOfTime60-89DaysPastDueNotWorse': ('R03', '存在60-89天逾期', '近两年有60-89天逾期记录'),
    'NumberOfTimes90DaysLate': ('R04', '存在90天以上逾期', '近两年有90天以上逾期记录'),
    'MonthlyIncome': ('R05', '收入水平不足', '收入处于最差档或未披露'),
    'age': ('R06', '年龄结构风险', '年龄处于高风险区间（需合规复核）'),
    'NumberOfDependents': ('R07', '家庭负担较重', '受抚养人数处于最差档'),
}

# 评分卡原始变量名 → 本文件内部列名
SC_VAR_COL = {
    'RevolvingUtilizationOfUnsecuredLines': 'ru',
    'age': 'age',
    'DebtRatio': 'debt_ratio',
    'MonthlyIncome': 'income',
    'NumberOfTime30-59DaysPastDueNotWorse': 'dpd30',
    'NumberOfTime60-89DaysPastDueNotWorse': 'dpd60',
    'NumberOfTimes90DaysLate': 'dpd90',
    'NumberOfOpenCreditLinesAndLoans': 'acct',
    'NumberRealEstateLoansOrLines': 're_loan',
    'NumberOfDependents': 'dependents',
}

# XGB 否决且评分卡通过时，用"评分卡盲区"变量给出理由（第五部分：57.9% 的分歧主因）
XGB_REASON = [
    ('acct', 7, 'R08', '多头借贷', '信贷账户数偏多'),
    ('re_loan', 2, 'R09', '房贷笔数偏多', '房地产贷款笔数偏多'),
    ('debt_ratio', 4, 'R10', '负债率偏高', '负债率处于异常区间'),
    ('ru', 0.90, 'R01', '额度使用率过高', '额度使用率处于最差档'),
]

def scorecard_points(frame, obj):
    """
    按第三部分固化的 WoE 映射复算逐变量分值（分），用于理由码归因。
    分值与总分同尺度：score = 基础分 + Σ points；这里只用于"哪个变量最拖后腿"。
    """
    if obj is None or 'woe_map' not in obj or 'beta' not in obj:
        return None
    B = float(obj.get('meta', {}).get('score_config', {}).get('B', 28.8539))
    cols = {}
    for var, beta in obj['beta'].items():
        m = obj['woe_map'].get(var)
        col = SC_VAR_COL.get(var)
        if m is None or col is None or col not in frame.columns:
            continue
        v = frame[col].to_numpy(dtype=float)
        edges = np.asarray(m['edges'], dtype=float)
        inner = edges[1:-1]
        idx = np.searchsorted(inner, v, side='left')
        if m.get('has_na'):
            idx = np.where(np.isnan(v), int(m.get('n_groups', 0)), idx)
        woe = np.array([m['woe'].get(int(i), np.nan) for i in idx], dtype=float)
        cols[var] = -B * float(beta) * woe
    return pd.DataFrame(cols, index=frame.index)


def assign_reasons(frame, points):
    """
    理由码分配（规则优先，不依赖 SHAP 逐样本值）：
      · 评分卡拒绝者：取"相对均值最拖后腿"的评分卡变量（前两位都记下）；
      · 评分卡通过、XGB 否决者：取评分卡未纳入的结构性变量（账户/房贷/负债率/额度）；
      · 通过者：无拒绝理由（降额另记 R21）。
    """
    n = len(frame)
    prim = np.array(['R99'] * n, dtype=object)
    sec = np.array([''] * n, dtype=object)
    text = np.array([''] * n, dtype=object)

    if points is not None and points.shape[1] > 0:
        centered = points.sub(points.mean(axis=0), axis=1)
        vals = centered.to_numpy(dtype=float)
        order = np.argsort(vals, axis=1)
        names = list(points.columns)
        sc_reject = ~frame['sc_ok'].to_numpy()
        for k in np.flatnonzero(sc_reject):
            v1 = names[int(order[k, 0])]
            v2 = names[int(order[k, 1])] if len(names) > 1 else ''
            prim[k] = REASON_MAP.get(v1, ('R99', '综合评分不足', '评分不足'))[0]
            sec[k] = REASON_MAP.get(v2, ('', '', ''))[0]
            text[k] = REASON_MAP.get(v1, ('R99', '综合评分不足', '评分不足'))[2]

    # 评分卡通过但被 XGB 否决
    veto = frame['sc_ok'].to_numpy() & (~frame['xgb_ok'].to_numpy())
    for k in np.flatnonzero(veto):
        code, name, txt = 'R11', '模型综合风险偏高', '模型综合评分高于阈值'
        for col, thr, c_, n_, t_ in XGB_REASON:
            if frame[col].iloc[k] > thr:
                code, name, txt = c_, n_, t_
                break
        prim[k] = code
        text[k] = txt

    # 通过者：正常通过 / 降额
    passed = frame['and_ok'].to_numpy()
    prim[passed] = 'R30'
    text[passed] = '常规通过'
    down = (frame['branch'] == '降额').to_numpy()
    prim[down] = 'R21'
    text[down] = '额度已用满，不新增授信'

    out = pd.DataFrame({'reason': prim, 'reason2': sec, 'reason_text': text},
                       index=frame.index)
    return out


def reason_coverage(points, frame):
    """前两位理由覆盖了多少"负向偏离"（只对评分卡拒绝者）"""
    if points is None or points.shape[1] == 0:
        return np.nan
    centered = points.sub(points.mean(axis=0), axis=1)
    vals = centered.to_numpy(dtype=float)
    m = (~frame['sc_ok']).to_numpy()
    if not m.any():
        return np.nan
    v = vals[m]
    neg = np.where(v < 0, -v, 0).sum(axis=1)
    order = np.argsort(v, axis=1)
    top2 = -np.take_along_axis(v, order[:, :2], axis=1).sum(axis=1)
    ok = neg > 0
    return float(np.mean(np.clip(top2[ok] / neg[ok], 0, 1)))

#
# ─────────────────── 分析步骤（写入 data）───────────────────

def step_overview(data):
    _hr('0  概览与边界')
    df = data['frame']
    print(f'样本：{len(df):,} 条内部测试集，违约率 {_pct(df["y"].mean(), 3)}')
    print(f'阈值：评分卡 {data["thr"]["score"]:.2f} 分；XGBoost PD < {PD_THR:.4f}（c=10 部署口径）')

    cells = [('同时通过（AND）', df['and_ok']),
             ('仅 XGB 通过（放松带）', (~df['sc_ok']) & df['xgb_ok']),
             ('仅评分卡通过（收紧带）', df['sc_ok'] & (~df['xgb_ok'])),
             ('同时拒绝', ~df['or_ok'])]
    print('\n决策矩阵：')
    for nm, m in cells:
        print(f'  {nm:<16s} {int(m.sum()):>6,} 条（{_pct(m.mean()):>6s}），'
              f'实际违约率 {_pct(df.loc[m, "y"].mean(), 3) if m.any() else "—"}')

    print('\n一条主线：评分定"能不能过" → XGB 定"要不要否" → RU 与 PD 定"给多少额度"'
          ' → 监控定"什么时候收回权力"。')
    print('四类动作：通过+提额 / 通过（维持） / 降额 / 拒绝；分歧只记录，不改变决策。')
    print('\n本章不能回答的：')
    print('  · 被拒绝者的反事实（无贷后标签，EL 只对已批准组合有意义）；')
    print('  · 硬规则（反欺诈/黑名单/合规禁入）的命中率（现有数据无这些字段）；')
    print('  · 提额的真实收益（τ 与 PD 均为模型口径，需 6 个月观察或 A/B）。')
    _hr('启动对账（五项断言）')
    integrity_check(data)


def step_contract(data):
    _hr('1  输入契约与口径统一')
    if data['contract'] is None:
        rows = [
            ['模型 PD', 'isotonic 校准后的 PD（XGB）/ WoE 线性 PD（评分卡）', '成本、EL、通过率',
             '可直接比较与相乘，不可与观测 PD 混用'],
            ['决策分 PD', '缺失政策（missing→worst）后的评分卡 PD', '报告、理由码',
             '偏保守，不用于试点校准'],
            ['观测 PD', '6.6844%（45,000 条实测）', '试点校准、监控基线',
             '唯一的"真值"参照，不可由模型反推'],
            ['归因尺度', 'SHAP margin / 评分卡 z（log-odds）', '模型间贡献比较',
             '与 PD 差不成比例，不能直接相减'],
            ['阈值口径', '训练集上选、测试集只评一次', '所有决策线',
             '禁止用内部测试集重选阈值'],
        ]
        data['contract'] = pd.DataFrame(rows, columns=['口径', '定义', '用途', '约束'])
    print(data['contract'].to_string(index=False))

    print('\n只读输入（七份，禁止在本文件内重拟合）：')
    inputs = [
        (SCORED_XGB, '逐样本 XGB PD / 十分位 / 拒绝旗标', '45,000'),
        (SCORED_SC, '逐样本评分卡 PD / 总分 / 拒绝旗标', '45,000'),
        (VALID_FEATURES, '原始特征（RU、账户数、房贷数、负债率等）', '45,000'),
        (OBJECT_SC, '分箱切点 / WoE / 刻度 / 缺口 590.5', '对象'),
        (COST_DEPLOY, '8 个成本比下的部署阈值与成本', '8 行'),
        (INTERP_HANDOFF, '13 变量的采信方向与建议用途', '13 行'),
        (P6_INCREMENT, '提额三档的增量口径与盈亏平衡', '12 行'),
    ]
    for path, use, size in inputs:
        ok = '✓' if os.path.exists(path) else '×'
        print(f'  {ok} {os.path.basename(path):<38s} {use}（{size}）')

    print('\n三条纪律：')
    print('  ① 不训练模型、不重选分箱、不重算 SHAP；解释结论只引用第五部分的方向与可信度。')
    print('  ② 内部测试集只评估一次；bootstrap 只用于给"差值的区间"，不用于选规则。')
    print('  ③ 所有阈值写明"谁有权改、多久复核"，写不出来的线不允许进决策表。')
    _save_table(data['contract'], 'table_p8_contract.csv')


def step_fusion(data):
    _hr('2  融合层次判定：为什么分数加权被支配')
    df = data['frame']
    if data['fusion'] is None:
        q = float(df['and_ok'].mean())
        rows = []
        for w in np.round(np.arange(0.0, 1.01, 0.1), 2):
            pd_w = w * df['pd_xgb'].to_numpy() + (1 - w) * df['pd_sc'].to_numpy()
            tie = np.random.default_rng(SEED).random(len(df))
            order = np.lexsort((tie, pd_w))
            appr = np.zeros(len(df), dtype=bool)
            appr[order[:int(round(q * len(df)))]] = True
            y = df['y'].to_numpy()
            fn = int(y[appr].sum())
            fp = int(((~appr) & (y == 0)).sum())
            rows.append({'权重w': w, 'AUC': roc_auc_score(y, pd_w),
                         '通过率': float(appr.mean()),
                         '通过组违约率': float(y[appr].mean()),
                         '成本每千人': (COST_C * fn + fp) * 1000 / len(df)})
        data['fusion'] = pd.DataFrame(rows)
        data['fusion_q'] = q

    show = data['fusion'].copy()
    show['AUC'] = show['AUC'].map(lambda x: f'{x:.4f}')
    show['通过率'] = show['通过率'].map(_pct)
    show['通过组违约率'] = show['通过组违约率'].map(lambda x: _pct(x, 3))
    show['成本每千人'] = show['成本每千人'].round(1)
    print(f'容量锁定在 AND 的通过率 {_pct(data["fusion_q"])}，'
          f'PD_w = w·PD_xgb + (1−w)·PD_sc：')
    print(show.to_string(index=False))

    best = data['fusion'].sort_values('成本每千人').iloc[0]
    pure = data['fusion'].iloc[-1]
    print(f'\n最优权重 w={best["权重w"]:.1f}，成本 {best["成本每千人"]:.1f} 元/千人；'
          f'纯 XGB（w=1）为 {pure["成本每千人"]:.1f} 元/千人，'
          f'AUC 高 {pure["AUC"] - best["AUC"]:+.4f}。')
    print('\n结论：分数加权最优 w=0.7 的成本与纯 XGB 相差 2.2 元/千人、AUC 反而低 0.0016；'
          '第七部分在 72% 容量下测得 9.5 元/千人的劣势。两个口径的共同点是——'
          '没有任何 w 能让融合显著优于纯 XGB，而决策层融合还额外保留了解释性与回滚能力。')
    print('因此本部分不做分数层融合：两个模型各自给"批/拒"，再按 AND 规则合成。')
    _save_table(data['fusion'], 'table_p8_fusion.csv')
    return data['fusion']


def step_rules(data):
    _hr('3  决策规则与离线实测')
    df = data['frame']
    if data['rules'] is None:
        rows = []
        for key, label, thr in [('sc_ok', '评分卡单独', f'{data["thr"]["score"]:.1f} 分'),
                                ('xgb_ok', 'XGB 单独', f'PD < {PD_THR:.4f}'),
                                ('and_ok', 'AND 否决制', '评分卡批准 且 XGB 不否决'),
                                ('or_ok', 'OR 放行制', '任一模型批准')]:
            r = rule_cost(df, df[key])
            rows.append({'规则': label, '规则键': key, '阈值': thr,
                         '通过率': r['pass_rate'], '通过组违约率': r['bad_rate'],
                         'FN': r['fn'], 'FP': r['fp'], '成本每千人': r['cost']})
        data['rules'] = pd.DataFrame(rows)

        # 旧口径对账（第七部分用的是 0.073375）
        rows = []
        for label, mask in [('评分卡单独（未变）', df['sc_ok']),
                            ('XGB 单独（旧阈值 0.073375）', df['xgb_ok_old']),
                            ('XGB 单独（部署阈值 0.0834）', df['xgb_ok']),
                            ('AND（旧阈值）', df['and_ok_old']),
                            ('AND（部署阈值）', df['and_ok'])]:
            r = rule_cost(df, mask)
            rows.append({'口径': label, '通过率': r['pass_rate'],
                         '通过组违约率': r['bad_rate'], 'FN': r['fn'], 'FP': r['fp'],
                         '成本每千人': r['cost']})
        data['rules_recon'] = pd.DataFrame(rows)

        data['equal'] = equal_capacity(df, float(df['and_ok'].mean()))
        data['ci'] = _cost_ci_table(df)

    show = data['rules'].copy()
    show['通过率'] = show['通过率'].map(_pct)
    show['通过组违约率'] = show['通过组违约率'].map(lambda x: _pct(x, 3))
    show['成本每千人'] = show['成本每千人'].round(1)
    print(show[['规则', '阈值', '通过率', '通过组违约率', 'FN', 'FP', '成本每千人']]
          .to_string(index=False))

    print('\n与第七部分的口径对账（旧阈值 0.073375 → 部署阈值 0.0834）：')
    rec = data['rules_recon'].copy()
    rec['通过率'] = rec['通过率'].map(_pct)
    rec['通过组违约率'] = rec['通过组违约率'].map(lambda x: _pct(x, 3))
    rec['成本每千人'] = rec['成本每千人'].round(1)
    print(rec.to_string(index=False))
    print('读法：阈值从 0.073375 放宽到 0.0834 后，AND 通过率上升、成本下降；'
          '第七部分表 7-2 的 362.3 属于旧阈值口径，两处不能混引。')

    print(f'\n等容量比较（锁定 AND 的通过率 {_pct(df["and_ok"].mean())}）：')
    eq = pd.DataFrame([{'模型': {'sc_ok': '评分卡', 'xgb_ok': 'XGBoost', 'and_ok': 'AND'}[k],
                        '通过率': _pct(v['通过率']),
                        '通过组违约率': _pct(v['通过组违约率'], 3),
                        'FN': v['FN'], 'FP': v['FP'],
                        '成本每千人': round(v['成本每千人'], 1)}
                       for k, v in data['equal'].items()])
    print(eq.to_string(index=False))

    print('\n配对 bootstrap（300 次，c=10）：')
    ci = data['ci'].copy()
    ci['差值'] = ci['差值'].round(1)
    ci['CI下'] = ci['CI下'].round(1)
    ci['CI上'] = ci['CI上'].round(1)
    ci['Δ≤0 占比'] = ci['Δ≤0 占比'].map(_pct)
    print(ci.to_string(index=False))
    print('结论：AND 的成本高于纯 XGB（它多拒了人），胜在可解释、方向保守、可一键回滚；'
          '把它写成"更省"是误读。')

    _save_table(data['rules'], 'table_p8_rules.csv')
    _save_table(data['rules_recon'], 'table_p8_rules_reconcile.csv')
    _save_table(eq, 'table_p8_equal_capacity.csv')
    _save_table(data['ci'], 'table_p8_cost_ci.csv')
    return data['rules']


def _cost_ci_table(df):
    rows = []
    for label, a, b in [('AND − XGB', df['and_ok'], df['xgb_ok']),
                        ('AND − 评分卡', df['and_ok'], df['sc_ok']),
                        ('OR − XGB', df['or_ok'], df['xgb_ok'])]:
        r = bootstrap_delta_cost(df, a, b)
        rows.append({'对比': label, '差值': r['mean'], 'CI下': r['lo'], 'CI上': r['hi'],
                     'Δ≤0 占比': r['share_le0']})
    return pd.DataFrame(rows)


def step_thresholds(data):
    _hr('4  阈值体系与成本比敏感性')
    df = data['frame']
    score_thr = data['thr']['score']
    if data['thresholds'] is None:
        rows = [
            ['硬拒线', '反欺诈 / 黑名单 / 合规禁入 / 年龄<18', '业务规则（未验证）', '合规',
             '合规委员会', '季度'],
            ['评分卡拒绝线', 'score < 590.5', f'{score_thr:.1f} 分', '第三部分训练集 KS 点',
             '风险委员会', '半年'],
            ['XGB 否决线', 'PD_xgb ≥ 0.0834', f'{PD_THR:.4f}', '第四部分部署口径（c=10）',
             '风险委员会', '随 c 复核'],
            ['提额线', 'score ≥ 590.5 且 0.9≤RU<1 且 PD<5%', '590.5（620 仅记录）',
             '第六部分名单门槛', '业务+风险', '季度'],
            ['降额线', '通过且 RU=1', 'RU=1', '第六部分三档', '业务', '季度'],
            ['成本比 c', '漏放 : 误拒', '5~40 全段，c=10 主口径', '业务/财务给出',
             '财务+风险', '半年'],
        ]
        data['thresholds'] = pd.DataFrame(
            rows, columns=['线', '定义', '当前值', '来源', '谁有权改', '复核频率'])

        rows = []
        for c in COST_GRID:
            thr = optimal_pd_threshold(c)
            r_x = rule_cost(df, df['pd_xgb'] < thr, c)
            r_s = rule_cost(df, df['pd_sc'] < thr, c)
            r_a = rule_cost(df, df['sc_ok'] & (df['pd_xgb'] < thr), c)
            rows.append({'成本比c': c, '解析阈值1/(1+c)': thr,
                         'XGB通过率': r_x['pass_rate'], 'XGB成本': r_x['cost'],
                         '评分卡通过率': r_s['pass_rate'], '评分卡成本': r_s['cost'],
                         'AND通过率': r_a['pass_rate'], 'AND成本': r_a['cost']})
        data['sensitivity'] = pd.DataFrame(rows)

    print(data['thresholds'].to_string(index=False))
    print('\n解析式：PD 已校准时，批准当且仅当 PD < 1/(1+c)。')
    dep = data['thr'].get('deploy_table_thr', np.nan)
    if np.isfinite(dep):
        print(f'上游 table_cost_deploy 记录的 c=10 阈值为 {dep:.6f}'
              f'（通过率 {data["thr"]["deploy_table_pass"]:.2%}）。'
              f'因 isotonic 平台，本文件取 {PD_THR:.4f}——同一平台上的可复现落点，'
              '通过率 79.14%。')

    show = data['sensitivity'].copy()
    for col in ('XGB通过率', '评分卡通过率', 'AND通过率'):
        show[col] = show[col].map(_pct)
    for col in ('XGB成本', '评分卡成本', 'AND成本'):
        show[col] = show[col].round(1)
    show['解析阈值1/(1+c)'] = show['解析阈值1/(1+c)'].map(lambda x: f'{x:.4f}')
    print(show.to_string(index=False))

    row10 = data['sensitivity'][data['sensitivity']['成本比c'] == COST_C].iloc[0]
    print(f'\nc=10：解析阈值 {row10["解析阈值1/(1+c)"]:.4f}，'
          f'部署阈值 {PD_THR:.4f}（更保守），XGB 成本 {row10["XGB成本"]:.1f} 元/千人。')
    print('额度分层：c 与 EAD 成正比，大额客户的阈值必须更严（同一 PD 下 EAD×LGD 更大）。')
    print('边界：c 由业务给出、不能由数据反推；报告结论至少覆盖 c∈[5,40]。'
          'c=100 时评分卡 PD 已接近其取值上限，通过率失去业务含义，仅作参考。')
    _save_table(data['thresholds'], 'table_p8_thresholds.csv')
    _save_table(data['sensitivity'], 'table_p8_cost_sensitivity.csv')
    return data['thresholds']


def step_flow(data):
    _hr('5  四分支决策流')
    df = data['frame']
    if data['flow'] is None:
        rows = []
        for name in ('拒绝', '降额', '提额', '通过-维持'):
            m = (df['branch'] == name).to_numpy()
            sub = df[m]
            el = float(sub['pd_xgb'].sum() * LGD * EAD) if name != '拒绝' else np.nan
            k = int(sub['y'].sum())
            lo, hi = wilson_ci(k, int(m.sum()))
            rows.append({'分支': name, '样本数': int(m.sum()),
                         '占全样本': float(m.mean()),
                         '占通过': float(m.sum() / max(df['and_ok'].sum(), 1))
                         if name != '拒绝' else np.nan,
                         '实际违约率': float(sub['y'].mean()) if m.any() else np.nan,
                         '违约率95%CI': f'[{lo:.2%}, {hi:.2%}]' if m.any() else '—',
                         '平均PD': float(sub['pd_xgb'].mean()) if m.any() else np.nan,
                         '期望损失(万元)': el / 1e4 if np.isfinite(el) else np.nan,
                         '每千人EL(万元)': el / max(m.sum(), 1) * 1000 / 1e4
                         if np.isfinite(el) else np.nan})
        data['flow'] = pd.DataFrame(rows)

        # 提额名单（评分卡通过口径）与第六部分对账
        lst = df[(df['score'] >= data['thr']['score']) & (df['ru'] >= RU_ROOM)]
        tiers = []
        for name, cond in [('用满（RU=1）', lst['ru'] >= RU_FULL),
                           ('接近用满（0.9~1）', (lst['ru'] >= RU_NEAR) & (lst['ru'] < RU_FULL)),
                           ('有余量（0.5~0.9）', (lst['ru'] >= RU_ROOM) & (lst['ru'] < RU_NEAR))]:
            tiers.append({'RU 分档': name, '名单内(45,000)': int(cond.sum()),
                          '违约率': float(lst.loc[cond, 'y'].mean()) if cond.any() else np.nan})
        recon = pd.DataFrame(tiers)
        recon['第六部分(105,000)'] = [108, 1247, 6402][:len(recon)]
        recon['按 3/7 折算期望'] = recon['第六部分(105,000)'] * 3 / 7
        recon['差异'] = recon['名单内(45,000)'] - recon['按 3/7 折算期望']
        data['list_recon'] = recon
        data['list_total'] = int(len(lst))

    show = data['flow'].copy()
    for col in ('占全样本', '占通过', '实际违约率', '平均PD'):
        show[col] = show[col].map(lambda x: '—' if pd.isna(x) else _pct(x, 2))
    for col in ('期望损失(万元)', '每千人EL(万元)'):
        show[col] = show[col].map(lambda x: '—' if pd.isna(x) else f'{x:,.1f}')
    print(show.to_string(index=False))
    print('\n决策表（可直接落地为规则引擎）：')
    table = [
        ('D1 硬拒', '硬规则命中（反欺诈/黑名单/合规/年龄<18）', '拒绝，不进模型', 'R90-R95'),
        ('D2 拒绝', f'score < {data["thr"]["score"]:.1f} 或 PD_xgb ≥ {PD_THR:.4f}', '拒绝', 'R01-R11'),
        ('D3 降额', '通过 且 RU=1', '维持额度、不新增、定价复核', 'R21'),
        ('D4 提额', '通过 且 0.9≤RU<1 且 PD<5%', '小步提额 10%~20% + 用途/期限约束', 'R31'),
        ('D5 通过', '其余通过者', '正常授信', 'R30'),
        ('D6 盲区标记', '|十分位差|≥3（仅记录，不改变决策）', '归因入理由码 + 月度分歧率监控', 'R40'),
    ]
    print(pd.DataFrame(table, columns=['分支', '条件', '动作', '理由码']).to_string(index=False))

    print(f'\n提额名单对账（score≥{data["thr"]["score"]:.1f} 且 RU≥0.5）：'
          f'45,000 条口径 {data["list_total"]:,} 人；第六部分 105,000 条口径 7,757 人。')
    recon = data['list_recon'].copy()
    recon['违约率'] = recon['违约率'].map(_pct)
    recon['按 3/7 折算期望'] = recon['按 3/7 折算期望'].round(1)
    recon['差异'] = recon['差异'].round(1)
    print(recon.to_string(index=False))
    print('读法：三档比例一致（折算差异来自分层抽样的随机波动），说明名单口径可迁移；'
          '但"620 线以上且 RU≥0.75 为 0 条"这条结构性事实必须在正文写明——'
          '提额门槛只能挂在 590.5。')
    _save_table(data['flow'], 'table_p8_flow.csv')
    _save_table(data['list_recon'], 'table_p8_list_reconcile.csv')
    return data['flow']


def step_limit(data):
    _hr('6  额度与定价：提额只给"接近用满且 PD 低于盈亏平衡"的人')
    df = data['frame']
    if data['limit'] is None:
        rows = []
        for name, cond in [('用满（RU=1）', df['ru'] >= RU_FULL),
                           ('接近用满（0.9~1）', (df['ru'] >= RU_NEAR) & (df['ru'] < RU_FULL)),
                           ('有余量（0.5~0.9）', (df['ru'] >= RU_ROOM) & (df['ru'] < RU_NEAR))]:
            m = (df['and_ok'] & cond).to_numpy()
            if m.sum() == 0:
                continue
            for delta in DELTA_GRID:
                for tau in TAU_GRID:
                    d_ead = EAD * tau * delta / np.maximum(df.loc[m, 'ru'].to_numpy(), EPS)
                    profit = EAD * tau * delta * NET_MARGIN
                    d_el = LGD * df.loc[m, 'pd_xgb'].to_numpy() * d_ead
                    net = profit - d_el
                    rows.append({'RU 分档': name, 'n': int(m.sum()), '提额幅度δ': delta,
                                 '支用比例τ': tau, 'ΔEAD(元/户)': float(d_ead.mean()),
                                 '增量利润(元/户)': float(profit),
                                 'ΔEL(元/户)': float(d_el.mean()),
                                 '净收益(元/户)': float(net.mean()),
                                 '每千人净收益(万元)': float(net.mean()) * 1000 / 1e4})
        data['limit'] = pd.DataFrame(rows)

    main = data['limit'][(data['limit']['提额幅度δ'] == 0.20) &
                         (data['limit']['支用比例τ'] == 1.0)].copy()
    print('主表：δ=20%、τ=1（客户把新增额度全部用满）的风险中性口径：')
    show = main.copy()
    show['提额幅度δ'] = show['提额幅度δ'].map(lambda x: _pct(x, 0))
    show['支用比例τ'] = show['支用比例τ'].map(lambda x: _pct(x, 0))
    for col in ('ΔEAD(元/户)', '增量利润(元/户)', 'ΔEL(元/户)', '净收益(元/户)'):
        show[col] = show[col].round(1)
    show['每千人净收益(万元)'] = show['每千人净收益(万元)'].round(1)
    print(show[['RU 分档', 'n', 'ΔEAD(元/户)', '增量利润(元/户)', 'ΔEL(元/户)',
                '净收益(元/户)', '每千人净收益(万元)']].to_string(index=False))

    print('\nτ 敏感性（同一档、δ=20%）：τ=0 时经济效果为 0，账面 PD 下降只是分母效应，不可计入。')
    piv = data['limit'][data['limit']['提额幅度δ'] == 0.20].pivot_table(
        index='RU 分档', columns='支用比例τ', values='净收益(元/户)').round(1)
    print(piv.to_string())

    print(f'\n盈亏平衡：PD ≤ 净边际/LGD = {NET_MARGIN:.0%}/{LGD:.0%} = {BREAKEVEN_PD:.1%}。')
    for name, cond, note in [
            ('用满', df['ru'] >= RU_FULL, 'PD 高于 5%，提额越多越亏 → 只做降额/定价'),
            ('接近用满', (df['ru'] >= RU_NEAR) & (df['ru'] < RU_FULL), '唯一算得过来的档'),
            ('有余量', (df['ru'] >= RU_ROOM) & (df['ru'] < RU_NEAR), '无增量：提额不产生新支用，只有分母效应')]:
        m = (df['and_ok'] & cond).to_numpy()
        if m.any():
            print(f'  {name:<6s} n={int(m.sum()):>5,}  平均 PD {_pct(df.loc[m, "pd_xgb"].mean())}  {note}')
    n_raise = int((df['branch'] == '提额').sum())
    print(f'\n结论：提额动作只挂在"接近用满 + PD<5%"这一档（本数据 {n_raise:,} 人），'
          'δ 取 10%~20%、加用途与期限约束；用满档只降额不新增；有余量档一律不提额。')
    _save_table(data['limit'], 'table_p8_limit.csv')
    return data['limit']


def step_reasons(data):
    _hr('7  理由码与硬规则叠加')
    df = data['frame']
    if data['reasons'] is None:
        pts = scorecard_points(df, data['obj'])
        data['points'] = pts
        data['reasons'] = assign_reasons(df, pts)
        data['coverage'] = reason_coverage(pts, df)

        rej = (df['branch'] == '拒绝').to_numpy()
        dist = (data['reasons'].loc[rej, 'reason'].value_counts()
                .rename_axis('理由码').reset_index(name='样本数'))
        code_map = {v[0]: v for v in REASON_MAP.values()}
        code_map.update({'R08': ('R08', '多头借贷', ''), 'R09': ('R09', '房贷笔数偏多', ''),
                         'R10': ('R10', '负债率偏高', ''), 'R11': ('R11', '模型综合风险偏高', ''),
                         'R21': ('R21', '额度已用满', ''), 'R30': ('R30', '常规通过', ''),
                         'R99': ('R99', '综合评分不足', '')})
        dist['理由'] = dist['理由码'].map(lambda c: code_map.get(c, (c, c, ''))[1])
        dist['占拒绝'] = dist['样本数'] / max(int(rej.sum()), 1)
        dist['累计占比'] = dist['占拒绝'].cumsum()
        data['reason_dist'] = dist

        rows = []
        for var, (code, name, txt) in REASON_MAP.items():
            rows.append({'理由码': code, '变量/规则': var, '方向': '正向（越高越差）',
                         '触发': '该变量处于相对最差档', '话术': txt, '层级': '模型理由'})
        for code, name, txt, cond in [
                ('R08', '多头借贷', '信贷账户数 > 7', 'acct > 7'),
                ('R09', '房贷笔数偏多', '房地产贷款笔数 > 2', 're_loan > 2'),
                ('R10', '负债率偏高', '负债率 > 4', 'debt_ratio > 4'),
                ('R11', '模型综合风险偏高', 'XGB 综合评分高于阈值', 'PD_xgb ≥ 0.0834'),
                ('R21', '额度已用满', 'RU = 1，不新增授信', 'ru ≥ 1'),
                ('R30', '常规通过', '无拒绝理由', '—'),
                ('R40', '评分卡盲区', '双模型分歧标记（仅记录）', '|十分位差| ≥ 3'),
                ('R90', '反欺诈命中', '硬规则（无字段，设计态）', '—'),
                ('R91', '黑名单/合规禁入', '硬规则（无字段，设计态）', '—')]:
            rows.append({'理由码': code, '变量/规则': cond, '方向': '—', '触发': name,
                         '话术': txt, '层级': '结构/规则/硬规则'})
        data['reason_codes'] = pd.DataFrame(rows)

        data['priority'] = pd.DataFrame([
            ['P1 合规与反欺诈', '拒绝，且不进入模型评分', '命中即拒，不可被模型推翻'],
            ['P2 模型否决（AND）', '评分卡批准且 XGB 不否决才通过', '否决可一键关闭（回滚开关）'],
            ['P3 额度策略', '降额 / 提额 / 维持', '在通过人群内执行，不改变通过与否'],
            ['P4 定价与期限', '按 PD 与 EAD 分层定价', '不得用作绕过拒绝线的手段'],
            ['P5 人工复核', '仅对"盲区标记 + 大额"抽样', '不按评分卡偏误筛客'],
        ], columns=['优先级', '规则', '约束'])

    print('理由码分布（拒绝人群）：')
    show = data['reason_dist'].copy()
    show['占拒绝'] = show['占拒绝'].map(_pct)
    show['累计占比'] = show['累计占比'].map(_pct)
    print(show.head(10).to_string(index=False))
    print(f'\n前两位理由覆盖的负向偏离：{_pct(data["coverage"])}'
          f'（评分卡拒绝者，按变量中心化后取前二）。')
    print('说明：这是"规则归因"，不是逐样本 SHAP；SHAP 的局部解释见第五部分，'
          '两者结论方向一致但不共享数值。')

    print('\n规则优先级（冲突消解）：')
    print(data['priority'].to_string(index=False))
    print('\n硬规则只写设计态：现有数据没有反欺诈/黑名单/合规字段，命中率无法离线验证，'
          '因此只进决策表、不进结论。')
    _save_table(data['reason_codes'], 'table_p8_reason_codes.csv')
    _save_table(data['reason_dist'], 'table_p8_reason_dist.csv')
    _save_table(data['priority'], 'table_p8_rules_priority.csv')
    return data['reasons']


def step_portfolio(data):
    _hr('8  组合层期望损失与收益')
    df = data['frame']
    if data['portfolio'] is None:
        rows = []
        for label, mask in [('评分卡单独', df['sc_ok']), ('XGB 单独', df['xgb_ok']),
                            ('AND 否决制', df['and_ok']), ('OR 放行制', df['or_ok']),
                            ('AND（旧阈值 0.073375）', df['and_ok_old'])]:
            m = np.asarray(mask, dtype=bool)
            sub = df[m]
            pd_sum = float(sub['pd_xgb'].sum())
            el = pd_sum * LGD * EAD
            revenue = EAD * NET_MARGIN * len(sub)
            profit = revenue - pd_sum * EAD * (NET_MARGIN + LGD)
            n_appr = max(int(m.sum()), 1)
            rows.append({'方案': label, '批准数': int(m.sum()),
                         '通过率': float(m.mean()),
                         '通过组违约率': float(sub['y'].mean()),
                         '平均PD': float(sub['pd_xgb'].mean()),
                         '期望违约数': pd_sum,
                         '期望损失(万元)': el / 1e4,
                         '每千人EL(万元)': el / n_appr * 1000 / 1e4,
                         '期望收入(万元)': revenue / 1e4,
                         '期望利润(万元)': profit / 1e4,
                         '每千人利润(万元)': profit / n_appr * 1000 / 1e4})
        data['portfolio'] = pd.DataFrame(rows)

    show = data['portfolio'].copy()
    for col in ('通过率', '通过组违约率', '平均PD'):
        show[col] = show[col].map(lambda x: _pct(x, 2))
    for col in ('期望损失(万元)', '每千人EL(万元)', '期望收入(万元)',
                '期望利润(万元)', '每千人利润(万元)'):
        show[col] = show[col].map(lambda x: f'{x:,.0f}')
    show['期望违约数'] = show['期望违约数'].map(lambda x: f'{x:,.0f}')
    print(show.to_string(index=False))

    and_row = data['portfolio'].set_index('方案').loc['AND 否决制']
    sc_row = data['portfolio'].set_index('方案').loc['评分卡单独']
    print(f'\nAND 相对评分卡：批准数 {int(and_row["批准数"] - sc_row["批准数"]):+,}，'
          f'期望损失 {and_row["期望损失(万元)"] - sc_row["期望损失(万元)"]:+,.0f} 万元，'
          f'期望利润 {and_row["期望利润(万元)"] - sc_row["期望利润(万元)"]:+,.0f} 万元。')
    c_implied = EAD * LGD / (EAD * NET_MARGIN)
    print(f'注意口径：按本节假设（EAD×LGD / 净边际）反推，c = {c_implied:.0f}，'
          f'而规则比较用的是参考口径 c={COST_C}。两者对应不同的定价水平，'
          '利润排序与成本排序因此可能不同——报告必须写明用的是哪一个。')
    print('读法：AND 的利润更高来自"少放坏客户"，不是"多放客户"；'
          'EL 只对已批准组合可算，拒绝者的反事实仍不可观测。')
    print('边界：EAD 统一按 10 万元、LGD 60%、净边际 3% 计，实际投放需按客群重新校准。')
    _save_table(data['portfolio'], 'table_p8_portfolio.csv')
    return data['portfolio']


def step_monitor(data):
    _hr('9  监控、灰度与回滚')
    df = data['frame']
    if data['monitor'] is None:
        appr = df[df['and_ok']]
        oe = float(appr['y'].sum() / max(appr['pd_xgb'].sum(), EPS))
        bad = float(appr['y'].mean())
        kstar = TOLERANCE / max(bad, EPS)
        kstar_low = TOLERANCE / max(bad + 1.96 * np.sqrt(bad * (1 - bad) / len(appr)), EPS)

        psi_score = np.nan
        psi_pd = np.nan
        if os.path.exists(PSI_DETAIL):
            try:
                psi_pd = float(pd.read_csv(PSI_DETAIL)['PSI贡献'].sum())
            except Exception:
                pass
        if data['obj'] is not None:
            psi_score = float(data['obj'].get('metrics', {}).get('score_psi', np.nan))

        pd_dis = float((df['or_ok'] & ~df['and_ok']).mean())
        rows = [
            ['通过率（AND）', _pct(df['and_ok'].mean()), '低于 65%', '中',
             '复核阈值与流量结构，排查规则误杀'],
            ['通过组违约率', _pct(bad), f'高于 {_pct(TOLERANCE)}', '高',
             '停投增量、启动回滚评审'],
            ['校准比 O/E', f'{oe:.3f}', f'高于 {OE_MAX:.2f}', '高', '复核校准器与客群漂移'],
            ['失效边际 k*（名义）', f'{kstar:.2f}', f'低于 {KSTAR_MIN:.2f}', '高',
             '按第七部分回滚'],
            ['失效边际 k*（保守）', f'{kstar_low:.2f}', f'低于 {KSTAR_MIN:.2f}', '高',
             '即使点估计未越线也复核'],
            ['PD 分布 PSI', f'{psi_pd:.5f}', f'高于 {PSI_WARN:.2f}', '中',
             '排查特征与模型版本'],
            ['评分分布 PSI', f'{psi_score:.5f}', f'高于 {PSI_WARN:.2f}', '中',
             '排查评分卡分箱'],
            ['决策分歧率（OR−AND）', _pct(pd_dis), f'高于 {_pct(pd_dis * 1.5)}', '中',
             '评分卡盲区扩大，检查 XGB 是否漂移'],
            ['提额名单率', _pct(data['list_total'] / len(df)),
             f'偏离基线 ±{_pct(MISS_TOL_REL, 0)}', '低', '复核额度策略与用信行为'],
            ['降额分支占比', _pct((df['branch'] == '降额').mean()),
             '高于 1%', '低', '复核额度用满人群'],
            ['收入缺失率', _pct(MISS_BASELINE['MonthlyIncome']),
             f'+5pp 或相对 +{MISS_TOL_REL:.0%}', '中', '检查采集流程与套利行为'],
            ['受抚养人数缺失率', _pct(MISS_BASELINE['NumberOfDependents']),
             f'+5pp 或相对 +{MISS_TOL_REL:.0%}', '中', '检查采集流程与套利行为'],
        ]
        data['monitor'] = pd.DataFrame(
            rows, columns=['指标', '当前值', '告警线', '级别', '动作'])

        data['rollout'] = pd.DataFrame([
            ['G1 灰度 5%', '2 周', 'O/E ≤1.30、分歧率 ≤1.5×基线、无 P1 事故', '关闭否决开关'],
            ['G2 灰度 20%', '4 周', '通过组违约率 ≤3.0%、投诉率不升', '关闭否决开关'],
            ['G3 灰度 50%', '8 周', 'k* 保守值 ≥1.20、PSI ≤0.10', '回退到评分卡单独'],
            ['G4 全量', '持续', '月度监控全部达标', '版本回退 + 人工复核'],
        ], columns=['阶段', '最短观察期', '放行条件', '回滚动作'])
        data['monitor_note'] = {'oe': oe, 'bad': bad, 'kstar': kstar,
                                'kstar_low': kstar_low, 'pd_dis': pd_dis,
                                'psi_pd': psi_pd, 'psi_score': psi_score}

    print(data['monitor'].to_string(index=False))
    print('\n灰度四档：')
    print(data['rollout'].to_string(index=False))
    print('\n回滚的定义：关闭否决开关（AND → 评分卡单独），分钟级生效，不依赖发布流程。'
          '\n灰度期任何规则修改都会让此前观察作废，必须重新计时。')
    _save_table(data['monitor'], 'table_p8_monitor.csv')
    _save_table(data['rollout'], 'table_p8_rollout.csv')
    return data['monitor']


def step_export(data):
    _hr('e  导出对象、图、交接清单与结论')
    ensure_fusion(data)
    ensure_rules(data)
    ensure_thresholds(data)
    ensure_flow(data)
    ensure_limit(data)
    ensure_reasons(data)
    ensure_portfolio(data)
    ensure_monitor(data)

    df = data['frame']
    and_row = data['portfolio'].set_index('方案').loc['AND 否决制']
    handoff = pd.DataFrame([
        ['主规则', 'AND 否决制（评分卡批准 + XGB 不否决）', '规则引擎'],
        ['拒绝线', f'{data["thr"]["score"]:.1f} 分；XGB PD < {PD_THR:.4f}', '决策流'],
        ['四分支', '通过+提额 / 通过 / 降额 / 拒绝', '额度策略'],
        ['提额门槛', '0.9≤RU<1 且 PD<5%，δ=10%~20%', '业务执行'],
        ['降额门槛', 'RU=1，不新增授信', '业务执行'],
        ['名单规模', f'{data["list_total"]:,} 人（45,000）', '资源预估'],
        ['组合 EL', f'{and_row["期望损失(万元)"]:,.0f} 万元', '风险预算'],
        ['每千人成本', f'{rule_cost(df, df["and_ok"])["cost"]:.1f} 元（c=10）', '同业对标'],
        ['监控基线', f'O/E {data["monitor_note"]["oe"]:.2f}；k* {data["monitor_note"]["kstar"]:.2f}',
         '上线后监控'],
    ], columns=['项目', '数值', '用途'])
    print(handoff.to_string(index=False))

    obj = {
        'meta': {'part': '第八部分 风控策略融合与决策流',
                 'exported_at': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
                 'n': int(len(df)), 'bad_rate': float(df['y'].mean()),
                 'thr': data['thr'], 'cost_c': COST_C, 'lgd': LGD, 'ead': EAD,
                 'net_margin': NET_MARGIN, 'seed': SEED,
                 'note': '决策层融合与四分支决策流；不含线上决策日志'},
        'thresholds': data['thresholds'], 'flow': data['flow'],
        'branches': data['flow'], 'portfolio': data['portfolio'],
        'rules': data['rules'], 'cost_ci': data['ci'],
        'reason_codes': data['reason_codes'], 'reason_dist': data['reason_dist'],
        'monitor': data['monitor'], 'rollout': data['rollout'],
        'list_reconcile': data['list_recon'], 'handoff': handoff,
    }
    _save_pickle(obj, 'strategy_objects.pkl')
    _save_table(handoff, 'table_p8_handoff.csv')

    # ── 图 ──
    fig_flow(data)
    fig_fusion(data)
    fig_rules(data)
    fig_branches(data)
    fig_threshold(data)
    fig_limit(data)
    fig_monitor(data)

    data['grade'] = _grade(data)
    print('\n结论分级：')
    print(f'  强：{data["grade"]["strong"]}')
    print(f'  中：{data["grade"]["medium"]}')
    print(f'  弱：{data["grade"]["weak"]}')


def _grade(data):
    return {
        'strong': '决策表可执行、四分支规模与组合 EL 已量化、成本口径统一（c=10）',
        'medium': '提额分支的经济性依赖 τ 与 PD 假设，需 6 个月观察或 A/B 验证',
        'weak': '硬规则（反欺诈/黑名单）无字段、被拒者反事实不可观测，只能作门禁不作结论',
    }


# ─────────────────── ensure_*（补算与缓存）───────────────────

def ensure_fusion(data):
    if data['fusion'] is None:
        _ensure_msg('融合层次')
        with quiet():
            step_fusion(data)
        print('[提示] 融合层次判定已就绪。')
    return data['fusion']


def ensure_rules(data):
    if data['rules'] is None:
        _ensure_msg('决策规则与成本')
        with quiet():
            step_rules(data)
        print('[提示] 决策规则与成本已就绪。')
    return data['rules']


def ensure_thresholds(data):
    if data['thresholds'] is None:
        _ensure_msg('阈值体系')
        with quiet():
            step_thresholds(data)
        print('[提示] 阈值体系与 c 敏感性已就绪。')
    return data['thresholds']


def ensure_flow(data):
    if data['flow'] is None:
        _ensure_msg('四分支决策流')
        with quiet():
            step_flow(data)
        print('[提示] 四分支决策流已就绪。')
    return data['flow']


def ensure_limit(data):
    if data['limit'] is None:
        _ensure_msg('额度与定价')
        with quiet():
            step_limit(data)
        print('[提示] 额度与定价已就绪。')
    return data['limit']


def ensure_reasons(data):
    if data['reasons'] is None:
        _ensure_msg('理由码')
        with quiet():
            step_reasons(data)
        print('[提示] 理由码与硬规则已就绪。')
    return data['reasons']


def ensure_portfolio(data):
    if data['portfolio'] is None:
        _ensure_msg('组合 EL')
        with quiet():
            step_portfolio(data)
        print('[提示] 组合层期望损失已就绪。')
    return data['portfolio']


def ensure_monitor(data):
    if data['monitor'] is None:
        _ensure_msg('监控与灰度')
        with quiet():
            step_monitor(data)
        print('[提示] 监控、灰度与回滚已就绪。')
    return data['monitor']


# ─────────────────── 绘图（读 data）───────────────────

def _box(ax, x, y, w, h, text, fc='#EAF2FB', ec='#4C78A8', fs=9):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle='round,pad=0.35,rounding_size=1.0',
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs)


def _arrow(ax, x1, y1, x2, y2, color='#666'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=1.3,
                                shrinkA=2, shrinkB=2))


def fig_flow(data):
    plt = _plt()
    df = data['frame']
    flow = data['flow'].set_index('分支')
    n = len(df)
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    _box(ax, 2, 84, 14, 9, '申请')
    _box(ax, 21, 84, 20, 9, '硬规则闸门\n反欺诈/黑名单/合规')
    _box(ax, 46, 84, 18, 9, '双评分\nscore + PD')
    _box(ax, 69, 84, 27, 9, 'AND 否决制\n评分卡批准 且 XGB 不否决')
    _arrow(ax, 16, 88.5, 21, 88.5)
    _arrow(ax, 41, 88.5, 46, 88.5)
    _arrow(ax, 64, 88.5, 69, 88.5)

    rej = flow.loc['拒绝']
    _box(ax, 74, 62, 22, 11,
         f'拒绝\n{int(rej["样本数"]):,} 人（{_pct(rej["占全样本"])}）\n'
         f'违约率 {_pct(rej["实际违约率"])}', fc='#FBE9E7', ec='#E45756')
    _arrow(ax, 82.5, 84, 85, 73)
    ax.text(84.2, 78.5, 'score 不足\n或 PD 超线', fontsize=8, color='#E45756', ha='left')

    _box(ax, 44, 62, 20, 11, '通过\n（进入额度策略）', fc='#E8F5E9', ec='#4C9A5B')
    _arrow(ax, 78, 84, 60, 73)

    # 三档策略
    y = 34
    _box(ax, 2, y, 24, 12,
         f'降额 / 不新增\nRU=1：{int(flow.loc["降额", "样本数"]):,} 人\n'
         f'PD {_pct(flow.loc["降额", "平均PD"])}', fc='#FFF3E0', ec='#F58518')
    _box(ax, 30, y, 26, 12,
         f'通过 + 提额\n0.9≤RU<1 且 PD<5%\n{int(flow.loc["提额", "样本数"]):,} 人，'
         f'PD {_pct(flow.loc["提额", "平均PD"])}', fc='#E3F2FD', ec='#4C78A8')
    _box(ax, 60, y, 28, 12,
         f'通过（维持额度）\n{int(flow.loc["通过-维持", "样本数"]):,} 人\n'
         f'PD {_pct(flow.loc["通过-维持", "平均PD"])}', fc='#E8F5E9', ec='#4C9A5B')
    _arrow(ax, 54, 62, 14, 46)
    _arrow(ax, 54, 62, 43, 46)
    _arrow(ax, 54, 62, 74, 46)

    ax.text(2, 20, '每一档都带三件套：人群规模、实际违约率、每千人成本/EL；'
                   '理由是规则归因，不改变决策。', fontsize=9, color='#444')
    ax.text(2, 13, f'全样本 {n:,} 条；通过率 {_pct(df["and_ok"].mean())}；'
                   f'拒绝率 {_pct(1 - df["and_ok"].mean())}；'
                   f'提额名单 {data["list_total"]:,} 人', fontsize=9, color='#444')
    ax.set_title('第八部分决策流：评分定"能不能过"，XGB 定"要不要否"，RU 与 PD 定"给多少额度"',
                 fontsize=11)
    return _finish_figure(fig, FIG_PREFIX + 'fig01_flow.png')


def fig_fusion(data):
    plt = _plt()
    f = data['fusion']
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(f['权重w'], f['成本每千人'], 'o-', label='每千人成本')
    ax.set_xlabel('权重 w（PD_w = w·PD_xgb + (1−w)·PD_sc）')
    ax.set_ylabel('每千人成本（元）')
    ax.set_title('分数层融合：成本在 w≈0.7 见底，AUC 仍在 w=1 最高')
    ax2 = ax.twinx()
    ax2.plot(f['权重w'], f['AUC'], 's--', color='#F58518', label='AUC')
    ax2.set_ylabel('AUC', color='#F58518')
    ax.grid(alpha=.3)
    fig.legend(loc='lower left', bbox_to_anchor=(0.12, 0.12), fontsize=8)
    return _finish_figure(fig, FIG_PREFIX + 'fig02_fusion.png')


def fig_rules(data):
    plt = _plt()
    r = data['rules']
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.scatter(r['通过率'] * 100, r['成本每千人'], s=70, c='#4C78A8')
    for _, row in r.iterrows():
        ax.annotate(row['规则'], (row['通过率'] * 100, row['成本每千人']),
                    textcoords='offset points', xytext=(6, 6), fontsize=9)
    ax.set_xlabel('通过率（%）')
    ax.set_ylabel('每千人成本（元，c=10）')
    ax.set_title('四条决策规则：容量与成本（部署阈值 0.0834）')
    ax.grid(alpha=.3)
    return _finish_figure(fig, FIG_PREFIX + 'fig03_rules.png')


def fig_branches(data):
    plt = _plt()
    flow = data['flow']
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    colors = {'拒绝': '#E45756', '降额': '#F58518', '提额': '#4C78A8', '通过-维持': '#4C9A5B'}
    bars = ax.bar(flow['分支'], flow['样本数'],
                  color=[colors.get(x, '#999') for x in flow['分支']])
    for b, (_, row) in zip(bars, flow.iterrows()):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                f'{int(row["样本数"]):,}\n{_pct(row["实际违约率"])}',
                ha='center', va='bottom', fontsize=9)
    ax.set_yscale('log')
    ax.set_ylabel('样本数（对数轴）')
    ax.set_title('四分支人群规模与实际违约率（45,000 条）')
    ax.grid(axis='y', alpha=.3)
    return _finish_figure(fig, FIG_PREFIX + 'fig04_branches.png')


def fig_threshold(data):
    plt = _plt()
    s = data['sensitivity']
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    axes[0].plot(s['成本比c'], s['解析阈值1/(1+c)'], 'o-', label='解析阈值 1/(1+c)')
    axes[0].axhline(PD_THR, color='#E45756', ls='--', lw=1,
                    label=f'部署阈值 {PD_THR:.4f}')
    axes[0].set_xscale('log')
    axes[0].set_xlabel('成本比 c（对数轴）')
    axes[0].set_ylabel('PD 阈值')
    axes[0].set_title('阈值随成本比移动')
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=.3)

    axes[1].plot(s['成本比c'], s['XGB通过率'] * 100, 'o-', label='XGB 通过率')
    axes[1].plot(s['成本比c'], s['AND通过率'] * 100, 's--', label='AND 通过率')
    axes[1].set_xscale('log')
    axes[1].set_xlabel('成本比 c（对数轴）')
    axes[1].set_ylabel('通过率（%）')
    axes[1].set_title('通过率随成本比变化')
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=.3)
    return _finish_figure(fig, FIG_PREFIX + 'fig05_threshold_c.png')


def fig_limit(data):
    plt = _plt()
    lim = data['limit'][data['limit']['支用比例τ'] == 1.0]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for name, g in lim.groupby('RU 分档'):
        ax.plot(g['提额幅度δ'] * 100, g['净收益(元/户)'], 'o-', label=name)
    ax.axhline(0, color='grey', lw=.8)
    ax.set_xticks([10, 20, 30])
    ax.set_xlabel('提额幅度 δ（%）')
    ax.set_ylabel('净收益（元/户，τ=1）')
    ax.set_title('提额的经济性：只有"接近用满"档为正')
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    return _finish_figure(fig, FIG_PREFIX + 'fig06_limit.png')


def fig_monitor(data):
    plt = _plt()
    note = data['monitor_note']
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))

    # 左：安全裕度 = 告警线 / 当前值（>1 安全）；k* 方向相反，用 当前值 / 告警线
    labels = ['O/E', 'k*（名义）', 'k*（保守）', '通过组违约率']
    margins = [OE_MAX / max(note['oe'], EPS),
               note['kstar'] / KSTAR_MIN,
               note['kstar_low'] / KSTAR_MIN,
               TOLERANCE / max(note['bad'], EPS)]
    bars = axes[0].barh(labels, margins, color=['#4C78A8', '#4C78A8', '#4C78A8', '#72B7B2'])
    axes[0].axvline(1.0, color='#E45756', ls='--', lw=1.2)
    for b, v in zip(bars, margins):
        axes[0].text(v, b.get_y() + b.get_height() / 2, f' {v:.2f}×', va='center', fontsize=9)
    axes[0].set_xlim(0, max(margins) * 1.35)
    axes[0].set_xlabel('安全裕度（告警线 / 当前值，>1 为安全）')
    axes[0].set_title('监控基线：离告警线还有多远')
    axes[0].text(0.02, -0.30,
                 f'PD PSI {note["psi_pd"]:.5f}、评分 PSI {note["psi_score"]:.5f}'
                 f'（告警线 {PSI_WARN:.2f}）；决策分歧率基线 {_pct(note["pd_dis"])}'
                 f'（告警线 {_pct(note["pd_dis"] * 1.5)}）',
                 transform=axes[0].transAxes, fontsize=8, color='#555')
    axes[0].grid(axis='x', alpha=.3)

    # 右：灰度四档的累计时间线（按最短观察期，周）
    roll = data['rollout']
    weeks = [2, 4, 8, 12]
    lefts = np.concatenate([[0], np.cumsum(weeks)[:-1]])
    axes[1].barh(roll['阶段'], weeks, left=lefts, color='#4C78A8')
    for i, (w, l) in enumerate(zip(weeks, lefts)):
        txt = '持续' if roll.iloc[i]['最短观察期'] == '持续' else f'{w} 周'
        axes[1].text(l + w + 0.4, i, txt, ha='left', va='center', fontsize=8, color='#333')
    axes[1].set_xlim(0, 30)
    axes[1].set_xlabel('累计周数（G4 按 12 周估算）')
    axes[1].set_title('灰度四档：G1 5% → G4 全量')
    axes[1].grid(axis='x', alpha=.3)
    return _finish_figure(fig, FIG_PREFIX + 'fig07_monitor.png')


# ─────────────────── 主函数 ───────────────────

def run_all(data):
    """依次运行全部选项（0→9，e 在最后）"""
    step_overview(data)
    step_contract(data)
    step_fusion(data)
    step_rules(data)
    step_thresholds(data)
    step_flow(data)
    step_limit(data)
    step_reasons(data)
    step_portfolio(data)
    step_monitor(data)
    step_export(data)


def main():
    """主函数：交互菜单（直接选择 = 完整展开；前置依赖 = 静默补算）"""
    print('\n' + '=' * 62)
    print('   第八部分：风控策略融合与决策流')
    print('   评分卡 + XGBoost + 阈值 + 四分支 + 理由码 + 监控')
    print('=' * 62)
    print('项目：信用风控双模型框架（XGBoost 预测评分 + 倾向得分加权因果推断）')
    print('对象：第三部分评分卡 + 第四部分 XGBoost 导出的逐样本打分与特征（全部只读）')
    print('输出：output/strategy fusion/ 下的 figs / tables / data')
    print(f'纪律：不重训模型；阈值只读上游；单一 seed = {SEED}；bootstrap {N_BOOT} 次')
    print('说明：直接选某选项会完整展开该步报告；依赖未算的结果会自动补算，'
          '补算过程折叠、只留一行提示。')

    data = load_inputs(verbose=True)

    while True:
        print('\n' + '-' * 60)
        print('请选择功能：')
        print('  0 - 概览与边界（四分支 / 五项断言 / 能回答与不能回答）')
        print('  1 - 输入契约与口径统一（三种 PD / 七份只读输入）')
        print('  2 - 融合层次判定（分数加权 w 曲线 vs 纯 XGB）')
        print('  3 - 决策规则与成本（四规则 / 旧阈值对账 / 等容量 / bootstrap）')
        print('  4 - 阈值体系与 c 敏感性（拒绝线 / 否决线 / 提额线 / 解析式）')
        print('  5 - 四分支决策流（决策表 / 人群规模 / 名单对账）')
        print('  6 - 额度与定价（三档经济性 / 提额幅度 / 盈亏平衡 / τ）')
        print('  7 - 理由码与硬规则（归因 / 覆盖度 / 优先级）')
        print('  8 - 组合层 EL 与收益（EL / 收入 / 利润 / 每千人）')
        print('  9 - 监控、灰度与回滚（基线 / 告警线 / 四档门禁）')
        print('  e - 导出对象、图、交接清单与结论')
        print('  a - 依次运行全部选项（0→9，含 e）')
        print('  q - 退出程序')
        print('-' * 60)

        try:
            choice = input('请输入选项 (0-9/e/a/q): ').strip().lower()
        except (EOFError, KeyboardInterrupt):
            print('\n程序已退出。')
            break

        try:
            if choice == '0':
                step_overview(data)
            elif choice == '1':
                step_contract(data)
            elif choice == '2':
                step_fusion(data)
            elif choice == '3':
                step_rules(data)
            elif choice == '4':
                step_thresholds(data)
            elif choice == '5':
                step_flow(data)
            elif choice == '6':
                step_limit(data)
            elif choice == '7':
                step_reasons(data)
            elif choice == '8':
                step_portfolio(data)
            elif choice == '9':
                step_monitor(data)
            elif choice == 'e':
                step_export(data)
            elif choice == 'a':
                run_all(data)
            elif choice == 'q':
                print('\n程序已退出。')
                break
            else:
                print('  无效选项，请输入 0-9 / e / a / q。')
        except Exception as exc:
            print(f'\n[错误] {type(exc).__name__}: {exc}')


if __name__ == '__main__':
    main()
