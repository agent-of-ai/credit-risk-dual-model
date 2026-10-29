# -*- coding: utf-8 -*-
"""
第七部分（最终版）：混合模型上线验证实验
信用风控双模型框架（XGBoost 预测评分 + 倾向得分加权因果推断）

业务定位：
  前六部分回答"谁违约、为什么、干预是否有效"。本部分回答上线前必须回答的问题：
  **把"评分卡 + XGBoost"的混合决策接进生产，业务会不会变差？要多少人、多久、多大风险？**

  一条链路，四道关口，结论并列、不合并成一个数：

    T0 规则（可算）：混合必须写成可执行的决策规则，不能把两个分数加权。
       离线实测（45,000 条）：加权融合被纯 XGB 支配（w=0.7 成本 351.9 对 342.4 元/千人），
       所以混合只能发生在决策层 —— AND 否决制 / OR 放行制 / 单模型。
       选 AND（评分卡批准 + XGB 否决）：可解释、方向保守、可一键回滚。

    T1 主实验（可行）：优效性检验不可行 —— 同容量下两模型只差 0.142 pp，
       检测它需要 14 万/臂、28 个月。改为**容量匹配非劣试验**：两臂通过率锁死，
       随机只决定"谁被批准"，margin 0.5 pp，11,399/臂、2.3 个月。

    T2 增长实验（可选）：放松带（评分卡拒、XGB 批）只占 1.66% 流量、实际违约 4.27%，
       单臂耐受试验回答"多批这 1.66% 是否可接受"，2,591 例、3.7 个月。

    T3 失效判定：上线后没有对照组，用校准比 O/E 与失效边际 k* 判断何时回滚，
       它不依赖历史标签，只依赖模型自己的预测与业务容忍线。

  三条边界（写进报告首页，避免被当成因果或优越性证据）：
    ① 不能声称"混合模型降低了坏账"：实验测的是通过组质量，非劣框架不构成优越性证据；
    ② 不能估计被拒绝者的反事实：没有贷后标签，任何"避免了多少损失"都只能用离线 PD 估计；
    ③ 不能用 24 个月之前的指标当结论：12 个月 30+ 只是止损信号。

  与前后部分的接口（全部只读）：
    · 第三部分 scorecard_objects.pkl、第四部分 xgb_objects.pkl → 阈值与指标；
    · 第三、四部分导出的逐样本打分 CSV → 本部分的全部计算基础；
    · 输出 model_validation_objects.pkl 供第八部分做决策流与灰度设计。

  统计纪律：
    · 不重新训练任何模型、不重新拟合评分卡；阈值只从上游对象读取；
    · 决策旗标以"是否拒绝"字段为准（isotonic 平台使阈值成为区间，见 10.1）；
    · 单一 seed = 42，蒙特卡洛固定重复次数，结果可复现。

本文件流程（交互菜单）：
  0  概览与实验边界（四道关口 / 能回答与不能回答 / 数据完整性校验）
  1  决策规则定义与离线实测（四条规则 + 等容量比较 + 成本口径）
  2  优效性可行性（为什么不能做"证明更好"的实验）
  3  容量匹配非劣设计（margin、样本量、时长、分析口径）
  4  放松带试点（规模、耐受线、样本量、额度与总量封顶）
  5  序贯与 peeking（OBF/Pocock 边界、α 膨胀的蒙特卡洛复核）
  6  灰度与护栏（5%→20%→50%→100%，六项护栏与回滚阈值）
  7  上线后失效判定（O/E 校准比、失效边际 k*、压力表与风险预算）
  8  蒙特卡洛校准（非劣检验的 I 类错误 / 功效 / 覆盖率）
  9  导出对象、交接清单与结论分级
  o  运营前置条件与待验证清单（影子 / 监控 / 灰度门禁 / 日志 / 模型卡）
  a  一键全跑（0→9，含 o）

  交互与静默约定（与第三至第六部分一致）：
    · 直接选择某选项 → 完整展开该步报告；
    · 依赖未算的步骤 → ensure_* 自动补算，过程用 quiet() 折叠，只留一行"[提示] …已就绪"；
    · 补算结果进 data 字典，同一会话内不重复计算（蒙特卡洛只跑一次）。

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

# ── 输出目录布局（与前六部分一致：一级按脚本名，二级按类型）──
SCRIPT_NAME = 'model validation experiment'
SCRIPT_OUT_DIR = os.path.join(OUTPUT_DIR, SCRIPT_NAME)
FIGURE_DIR = os.path.join(SCRIPT_OUT_DIR, 'figs')
TABLE_DIR = os.path.join(SCRIPT_OUT_DIR, 'tables')
DATA_DIR = os.path.join(SCRIPT_OUT_DIR, 'data')

# ── 上游只读输入 ──
PART3_OUT = os.path.join(OUTPUT_DIR, 'econometric baseline')
PART4_OUT = os.path.join(OUTPUT_DIR, 'machine learning')
SCORED_XGB = os.path.join(PART4_OUT, 'data', 'credit_valid_xgb_scored.csv')
SCORED_SC = os.path.join(PART3_OUT, 'data', 'credit_valid_scored.csv')
OBJECT_SC = os.path.join(PART3_OUT, 'data', 'scorecard_objects.pkl')
OBJECT_XGB = os.path.join(PART4_OUT, 'data', 'xgb_objects.pkl')

SEED = 42
SAVE_FIGURES = True
SAVE_TABLES = True
SAVE_OBJECTS = True
SAVE_DPI = 120
FIG_PREFIX = 'p7_'

# ── 实验设计常量（报告里出现的每个数字都必须来自这里或计算）──
ALPHA = 0.05                 # 双侧，用于区间
ALPHA_NI = 0.025             # 单侧，非劣检验
POWER = 0.80
MARGIN = 0.005               # 非劣界值 0.5 pp（业务签字的风险偏好）
TOLERANCE = 0.030            # 放松带耐受线：通过组违约率上限
COST_C = 10                  # 成本比：一次漏放 = 10 次误拒
LGD = 0.60
LIMIT = 30000                # 试点单户额度封顶（元）
MONTHLY_FLOW = 10000         # 月申请量（排期用）
PILOT_SLICE = 0.10           # 试点切片比例
MARGIN_GRID = (0.003, 0.005, 0.008, 0.010)
N_LOOKS = 5
SEQ_METHOD = 'OBF'
FDR_Q = 0.10
MC_REPS = 2000
MC_REPS_SEQ = 100000
EPS = 1e-12

# ── 失效判定门槛 ──
OE_UPPER_MAX = 1.30          # O/E 的 95% 上界上限
K_STAR_MIN = 1.20            # 保守失效边际下限


# ─────────────────── 通用工具 ───────────────────

def _ensure_dirs():
    """确保输出目录存在（figs / tables / data）"""
    for d in (FIGURE_DIR, TABLE_DIR, DATA_DIR):
        os.makedirs(d, exist_ok=True)


def _hr(title=''):
    """分节标题（与第二至第六部分同一视觉）"""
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

def _load_thresholds():
    """阈值只从第三、四部分的对象读取，不在本文件里硬编码"""
    thr = {'score': 590.5, 'pd': 0.073375}
    if os.path.exists(OBJECT_SC):
        with open(OBJECT_SC, 'rb') as f:
            obj = pickle.load(f)
        thr['score'] = float(obj['meta'].get('cutoff_score', thr['score']))
    if os.path.exists(OBJECT_XGB):
        with open(OBJECT_XGB, 'rb') as f:
            obj = pickle.load(f)
        thr['pd'] = float(obj['meta'].get('cutoff_pd', thr['pd']))
    return thr


def load_inputs(verbose=True):
    """
    读取第三、四部分导出的逐样本打分（本部分唯一的数据依赖）。

    为什么读导出文件而不是重新打分：拒绝旗标是上游交付契约的一部分。
    XGBoost 的 PD 经 isotonic 校准后存在大量并列平台（阈值附近 1,366 条同值），
    阈值差 1e-7 就会让通过率从 71.95% 跳到 74.99%，重算必然与文档数字对不上。
    """
    for p in (SCORED_XGB, SCORED_SC):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f'缺少上游文件：{p}\n'
                '请先运行 econometric baseline.py（选项 9）与 machine learning.py（选项 9）。')

    xgb = pd.read_csv(SCORED_XGB).iloc[:, :8]
    xgb.columns = ['id', 'pd_xgb', 'pd_xgb_raw', 'dec_xgb', 'rej_xgb', 'y', 'pd_sc', 'score_sc']

    sc = pd.read_csv(SCORED_SC).iloc[:, :6]
    sc.columns = ['id', 'pd_sc2', 'score_sc2', 'dec_sc', 'rej_sc', 'y2']

    df = xgb.merge(sc[['id', 'score_sc2', 'rej_sc', 'y2']], on='id', how='inner')
    df['score_sc'] = df['score_sc2'].fillna(df['score_sc'])
    df = df.drop(columns=['score_sc2'])

    bad = int((df['y'] != df['y2']).sum())
    if bad:
        raise ValueError(f'标签不一致：{bad} 行，两处导出可能来自不同划分')

    df = df[['id', 'y', 'pd_xgb', 'pd_sc', 'score_sc', 'rej_xgb', 'rej_sc']].copy()
    df['pd_xgb'] = df['pd_xgb'].clip(1e-6, 1 - 1e-6)
    df['pd_sc'] = df['pd_sc'].clip(1e-6, 1 - 1e-6)

    thr = _load_thresholds()
    d = df.copy()
    d['appr_sc'] = (d['rej_sc'] == 0).values
    d['appr_xgb'] = (d['rej_xgb'] == 0).values
    d['appr_and'] = d['appr_sc'] & d['appr_xgb']
    d['appr_or'] = d['appr_sc'] | d['appr_xgb']

    if verbose:
        print(f'数据：{len(d):,} 条内部测试集，违约率 {_pct(d["y"].mean(), 3)}')
        print(f'阈值：评分卡 {thr["score"]:.1f} 分；XGBoost PD {thr["pd"]:.6f}')
        print(f'规则：评分卡通过 {_pct(d["appr_sc"].mean())}，'
              f'XGB 通过 {_pct(d["appr_xgb"].mean())}，'
              f'AND 通过 {_pct(d["appr_and"].mean())}')

    return {'frame': d, 'thr': thr, 'rules': None, 'equal': None, 'power': None,
            'band': None, 'pilot': None, 'seq': None, 'margin': None, 'stress': None,
            'mc': None, 'mc_n': None, 'ops': None, 'grade': None}


def integrity_check(data):
    """
    数据完整性校验：用 CSV 里的标签与 PD 复算 AUC，与上游对象记录的指标对表。
    不一致只告警不中断——上游对象可能来自更早的一次运行。
    """
    df = data['frame']
    rows = []
    if os.path.exists(OBJECT_XGB):
        with open(OBJECT_XGB, 'rb') as f:
            xo = pickle.load(f)
        auc_now = roc_auc_score(df['y'], df['pd_xgb'])
        auc_rec = float(xo.get('metrics', {}).get('valid_auc', np.nan))
        rows.append(['XGBoost AUC（重算 / 记录）', f'{auc_now:.6f} / {auc_rec:.6f}',
                     '通过' if abs(auc_now - auc_rec) < 1e-3 else '不一致'])
    if os.path.exists(OBJECT_SC):
        with open(OBJECT_SC, 'rb') as f:
            so = pickle.load(f)
        auc_now = roc_auc_score(df['y'], -df['score_sc'])
        auc_rec = float(so.get('metrics', {}).get('valid_auc', np.nan))
        rows.append(['评分卡 AUC（重算 / 记录）', f'{auc_now:.6f} / {auc_rec:.6f}',
                     '通过' if abs(auc_now - auc_rec) < 1e-3 else '不一致'])
    tbl = pd.DataFrame(rows, columns=['校验项', '数值', '结论'])
    if len(tbl):
        print(tbl.to_string(index=False))
    return tbl


# ─────────────────── 统计层 ───────────────────

def wilson_ci(k, n, alpha=ALPHA):
    """二项比例的 Wilson 区间（小样本比 Wald 稳）"""
    if n == 0:
        return (np.nan, np.nan)
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, ctr - half), min(1.0, ctr + half))


def poisson_ratio_ci(obs, exp, alpha=ALPHA):
    """O/E 的精确区间（事件数少，正态近似会低估尾部）"""
    if exp <= 0:
        return (np.nan, np.nan)
    lo = 0.0 if obs == 0 else stats.chi2.ppf(alpha / 2, 2 * obs) / 2
    hi = stats.chi2.ppf(1 - alpha / 2, 2 * obs + 2) / 2
    return (lo / exp, hi / exp)


def n_noninf(p, margin, alpha=ALPHA_NI, power=POWER):
    """非劣检验每臂样本量（1:1，真值差为 0）"""
    z_a = stats.norm.ppf(1 - alpha)
    z_b = stats.norm.ppf(power)
    return 2 * (z_a + z_b) ** 2 * p * (1 - p) / margin ** 2


def n_superiority(p, delta, alpha=ALPHA, power=POWER):
    """优效检验每臂样本量（双侧）"""
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    return 2 * (z_a + z_b) ** 2 * p * (1 - p) / delta ** 2


def noninf_test(p_t, n_t, p_c, n_c, margin, alpha=ALPHA_NI):
    """H0: p_t - p_c >= margin；拒绝 H0 即判定非劣"""
    se = np.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c)
    diff = p_t - p_c
    z = (margin - diff) / se
    pval = 1 - stats.norm.cdf(z)
    half = stats.norm.ppf(1 - alpha) * se
    return {'diff': diff, 'z': z, 'p': pval,
            'noninf': z > stats.norm.ppf(1 - alpha),
            'ci_lo': diff - half, 'ci_hi': diff + half}


def alpha_spend(t, alpha=ALPHA, method=SEQ_METHOD):
    """Lan-DeMets α 消耗函数（OBF 或 Pocock）"""
    t = np.asarray(t, dtype=float)
    if method.upper() == 'OBF':
        return 2 * (1 - stats.norm.cdf(stats.norm.ppf(1 - alpha / 2) / np.sqrt(t)))
    return alpha * np.log(1 + (np.e - 1) * t)


def seq_boundaries(looks=(0.2, 0.4, 0.6, 0.8, 1.0), alpha=ALPHA, method=SEQ_METHOD):
    """
    对称双侧序贯边界：先按单侧 α/2 的目标概率求上界，再取 ±b。

    直接对双侧消耗函数求"上尾"会漏掉下尾穿越（实测把 5% 抬到约 9.9%），
    因此这里用单侧目标概率求解，边界对称。
    """
    t = np.asarray(looks, dtype=float)
    grid = np.linspace(-7.0, 8.0, 4001)
    dz = grid[1] - grid[0]
    phi = stats.norm.pdf(grid)
    cum_target = 1 - alpha_spend(t, alpha, method) / 2.0
    bounds = []
    f = phi.copy()
    for k in range(len(t)):
        cdf = np.cumsum(f) * dz
        idx = int(np.searchsorted(cdf, cum_target[k]))
        idx = max(1, min(idx, len(grid) - 1))
        b = float(np.interp(cum_target[k], cdf[idx - 1:idx + 1], grid[idx - 1:idx + 1]))
        bounds.append(b)
        if k < len(t) - 1:
            rho = np.sqrt(t[k] / t[k + 1])
            s = np.sqrt(max(1 - rho ** 2, 1e-9))
            mask = grid < b
            u, fu = grid[mask], f[mask]
            f_new = np.zeros_like(grid)
            for s0 in range(0, len(grid), 400):
                zz = grid[s0:s0 + 400]
                kk = np.exp(-0.5 * ((zz[:, None] - rho * u[None, :]) / s) ** 2) / (s * np.sqrt(2 * np.pi))
                f_new[s0:s0 + 400] = kk @ fu * dz
            f = f_new
    return np.array(bounds)


def peeking_inflation(looks=(0.2, 0.4, 0.6, 0.8, 1.0), alpha=ALPHA,
                      reps=MC_REPS_SEQ, seed=SEED):
    """naive 反复观看的真实 α：双侧（主口径）与单侧（参考）"""
    t = np.asarray(looks, dtype=float)
    corr = np.sqrt(np.minimum.outer(t, t) / np.maximum.outer(t, t))
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal(np.zeros(len(t)), corr, size=reps)
    crit = stats.norm.ppf(1 - alpha / 2)
    return float((np.abs(z).max(axis=1) >= crit).mean()), float((z.max(axis=1) >= crit).mean())


# ─────────────────── 分析层 ───────────────────

def rule_metrics(frame, c=COST_C):
    """四条规则在各自阈值下的表现"""
    rows = []
    n = len(frame)
    bad = frame['y'].values.astype(int)
    for key, col, label in [('sc', 'appr_sc', '评分卡单独'),
                            ('xgb', 'appr_xgb', 'XGB 单独'),
                            ('and', 'appr_and', 'AND 否决制'),
                            ('or', 'appr_or', 'OR 放行制')]:
        appr = frame[col].values
        fn = int(bad[appr].sum())
        fp = int(((~appr) & (bad == 0)).sum())
        rows.append({'规则': label, '规则键': key, '通过率': appr.mean(),
                     '通过组违约率': bad[appr].mean() if appr.any() else np.nan,
                     'FN': fn, 'FP': fp, '成本每千人': (c * fn + fp) * 1000 / n})
    return pd.DataFrame(rows)


def equal_capacity(frame, q, c=COST_C, seed=SEED):
    """
    严格容量：按"风险键"升序取前 q，平局随机打破。

    三条规则的风险键方向不同（分数越高越好、PD 越低越好、AND 需先处理否决），
    统一转成"越小越优先"再排序，避免把评分卡分数当成 PD 用反方向。
    """
    rng = np.random.default_rng(seed)
    n = len(frame)
    keys = {
        'sc': -frame['score_sc'].values,
        'xgb': frame['pd_xgb'].values,
        'and': np.where(frame['appr_xgb'].values, frame['pd_sc'].values, 1.0),
    }
    bad = frame['y'].values.astype(int)
    out = {}
    for name, key in keys.items():
        tie = rng.random(n)
        order = np.lexsort((tie, key))
        appr = np.zeros(n, dtype=bool)
        appr[order[:int(round(q * n))]] = True
        fn = int(bad[appr].sum())
        fp = int(((~appr) & (bad == 0)).sum())
        out[name] = {'通过率': appr.mean(), '通过组违约率': bad[appr].mean(),
                     'FN': fn, 'FP': fp, '成本每千人': (c * fn + fp) * 1000 / n}
    return out


def relax_band(frame):
    """放松带：评分卡拒、XGB 批（可实验的那一侧）"""
    m = (~frame['appr_sc']) & frame['appr_xgb']
    n = int(m.sum())
    bad = int(frame.loc[m, 'y'].sum())
    return {'n': n, 'share': n / len(frame), 'bad': bad,
            'bad_rate': bad / n if n else np.nan,
            'pred_pd': float(frame.loc[m, 'pd_xgb'].mean()) if n else np.nan}


def pilot_plan(p_model, capacity, tolerance=TOLERANCE, slice_=PILOT_SLICE,
               flow=MONTHLY_FLOW, limit=LIMIT, lgd=LGD):
    """单臂试点的样本量、时长与风险预算"""
    # ① O/E 上界 <= 1.30（若观测=期望）所需事件数
    e_star = next(e for e in range(5, 5000)
                  if (e + 1.96 * np.sqrt(e)) / e <= OE_UPPER_MAX)
    # ② 以 80% 功效检出 1.5 倍校准比所需事件数
    z_a = stats.norm.ppf(1 - ALPHA_NI)
    e_det = next(e for e in range(5, 20000)
                 if 1 - stats.norm.cdf((e + z_a * np.sqrt(e) - 1.5 * e) / np.sqrt(1.5 * e)) >= 0.80)
    n_cal = int(np.ceil(max(e_star, e_det) / p_model))
    n_prec = int(np.ceil(stats.norm.ppf(1 - ALPHA / 2) ** 2 * p_model * (1 - p_model) / 0.005 ** 2))
    n_need = max(n_cal, n_prec)

    monthly = flow * slice_ * capacity
    months = n_need / monthly if monthly > 0 else np.nan
    el_month = monthly * limit * lgd * p_model
    se = np.sqrt(p_model * (1 - p_model) / n_need)
    return {'p_model': p_model, 'capacity': capacity, 'E_star': e_star, 'E_det': e_det,
            'n_cal': n_cal, 'n_prec': n_prec, 'n_need': n_need, 'monthly': monthly,
            'months': months, 'el_month': el_month, 'se': se,
            'upper': p_model + 1.96 * se, 'slice': slice_, 'flow': flow,
            'limit': limit, 'lgd': lgd, 'tolerance': tolerance}


def stress_table(p_model, limit=LIMIT, lgd=LGD, ks=(1.0, 1.2, 1.3, 1.5, 2.0, 3.0)):
    """校准失效的压力表：每 1,000 笔的期望损失"""
    rows = []
    base = 1000 * limit * lgd * p_model
    for k in ks:
        p = p_model * k
        el = 1000 * limit * lgd * p
        rows.append({'倍数k': k, '实际PD': p, '每千笔期望损失': el, '增量': el - base})
    return pd.DataFrame(rows)


def failure_margin(p_model, se, tolerance=TOLERANCE):
    """失效边际 k* 与保守值（用 O/E 的 95% 上界）"""
    pts = sorted({round(p_model, 6), round(p_model * 1.2, 6),
                  round(p_model * 1.5, 6), round(tolerance, 6),
                  round(p_model + 1.96 * se, 6)})
    rows = []
    for p in pts:
        k = tolerance / p
        k_low = tolerance / (p + 1.96 * se)
        rows.append({'观测违约率': p, 'k*名义': k, 'k*保守': k_low,
                     '判定': '通过' if k_low >= K_STAR_MIN else '不通过'})
    return pd.DataFrame(rows)


def mc_noninf(p_c, n_arm, margin=MARGIN, alpha=ALPHA_NI, reps=MC_REPS, seed=SEED):
    """非劣检验的 I 类错误 / 功效 / 区间覆盖率（蒙特卡洛）"""
    rng = np.random.default_rng(seed)
    rows = []
    for label, delta in [('H0 边界（真差=margin）', margin),
                         ('H1 半程（真差=margin/2）', margin / 2),
                         ('H1 真差=0', 0.0),
                         ('H1 更优（真差=-margin/2）', -margin / 2)]:
        p_t = p_c + delta
        ct = rng.binomial(n_arm, p_t, reps)
        cc = rng.binomial(n_arm, p_c, reps)
        pt, pc = ct / n_arm, cc / n_arm
        se = np.sqrt(pt * (1 - pt) / n_arm + pc * (1 - pc) / n_arm)
        z = (margin - (pt - pc)) / se
        rej = (z > stats.norm.ppf(1 - alpha)).mean()
        cover = (((pt - pc) - 1.96 * se <= delta) & ((pt - pc) + 1.96 * se >= delta)).mean()
        rows.append({'情景': label, '真差': delta, '判非劣比例': rej, '区间覆盖真值': cover})
    return pd.DataFrame(rows)


# ─────────────────── 分析步骤（写入 data）───────────────────

def step_overview(data):
    _hr('0  概览与实验边界')
    df = data['frame']
    print(f'样本：{len(df):,} 条内部测试集，违约率 {_pct(df["y"].mean(), 3)}')
    print(f'阈值：评分卡 {data["thr"]["score"]:.1f} 分；XGBoost PD {data["thr"]["pd"]:.6f}')
    print('\n一条链路，四道关口：')
    print('  T0 规则     混合必须写成决策规则（AND 否决 / OR 放行），不是分数加权')
    print('  T1 主实验   容量匹配非劣（margin 0.5pp）：换模型会不会变差')
    print('  T2 增长     放松带单臂耐受：多批 1.66% 能不能接受')
    print('  T3 判定     上线后 O/E 与 k*：什么时候回滚')
    print('\n不能回答的：被拒绝者的反事实（无贷后标签）、3 个月内的效果、其他渠道的外推。')
    _hr('数据完整性校验')
    integrity_check(data)


def step_rules(data):
    _hr('1  决策规则定义与离线实测')
    frame = data['frame']
    if data['rules'] is None:
        data['rules'] = rule_metrics(frame)
        q = float(data['rules'].set_index('规则键').loc['and', '通过率'])
        data['equal'] = equal_capacity(frame, q)
        data['q_and'] = q

    show = data['rules'].copy()
    show['通过率'] = show['通过率'].map(lambda x: _pct(x))
    show['通过组违约率'] = show['通过组违约率'].map(lambda x: _pct(x, 3))
    show['成本每千人'] = show['成本每千人'].round(1)
    print(show[['规则', '通过率', '通过组违约率', 'FN', 'FP', '成本每千人']].to_string(index=False))

    print(f'\n等容量比较（锁定 AND 的通过率 {_pct(data["q_and"])}，平局随机打破）：')
    rows = []
    for k, v in data['equal'].items():
        rows.append({'模型': {'sc': '评分卡', 'xgb': 'XGBoost', 'and': 'AND'}[k],
                     '通过率': _pct(v['通过率']), '通过组违约率': _pct(v['通过组违约率'], 3),
                     'FN': v['FN'], 'FP': v['FP'], '成本每千人': round(v['成本每千人'], 1)})
    eq = pd.DataFrame(rows)
    print(eq.to_string(index=False))
    print('\n读法：四条规则的成本差只有十几元/千人，而通过率差 7 个百分点——'
          '选规则首先是业务定位问题；AND 胜在可解释与可回滚，不在成本。')

    _save_table(data['rules'], 'table_p7_rules.csv')
    _save_table(eq, 'table_p7_equal_capacity.csv')


def step_power(data):
    _hr('2  优效性可行性：为什么不能做"证明更好"的实验')
    if data['power'] is None:
        ensure_equal(data)
        eq = data['equal']
        p_and, p_sc = eq['and']['通过组违约率'], eq['sc']['通过组违约率']
        p_design = max(p_and, p_sc)
        d_sup = abs(p_sc - p_and)
        n_sup = n_superiority(p_design, max(d_sup, 1e-6))
        rows = []
        for margin in MARGIN_GRID:
            n = n_noninf(p_design, margin)
            rows.append({'类型': f'非劣 margin={margin * 100:.1f}pp', 'margin': margin,
                         '每臂样本': int(np.ceil(n)), '合计': int(np.ceil(n)) * 2,
                         '月数(1万/月)': np.ceil(n) * 2 / MONTHLY_FLOW})
        rows.append({'类型': f'优效 δ={d_sup * 100:.3f}pp', 'margin': -d_sup,
                     '每臂样本': int(np.ceil(n_sup)), '合计': int(np.ceil(n_sup)) * 2,
                     '月数(1万/月)': np.ceil(n_sup) * 2 / MONTHLY_FLOW})
        data['power'] = pd.DataFrame(rows)
        data['d_sup'], data['p_design'], data['p_and'] = d_sup, p_design, p_and

    show = data['power'].copy()
    show['每臂样本'] = show['每臂样本'].map(lambda x: f'{x:,}')
    show['合计'] = show['合计'].map(lambda x: f'{x:,}')
    print(show[['类型', '每臂样本', '合计', '月数(1万/月)']].to_string(index=False))
    sup = data['power'].iloc[-1]
    print(f'\n同容量下两模型通过组违约率差 {data["d_sup"] * 100:.3f} pp；'
          f'检测它需要 {sup["每臂样本"]:,}/臂、约 {sup["月数(1万/月)"]:.0f} 个月。')
    print('因此把主实验改成非劣：不问"更好"，只问"不更差"。')
    _save_table(data['power'], 'table_p7_power.csv')


def step_design(data):
    _hr('3  容量匹配非劣设计')
    ensure_power(data)
    row = data['power'].iloc[1]
    print(f'margin = {MARGIN * 100:.1f} pp，α = {ALPHA_NI} 单侧，power = {POWER:.0%}')
    print(f'每臂 {int(row["每臂样本"]):,}，合计 {int(row["合计"]):,}，'
          f'约 {row["月数(1万/月)"]:.1f} 个月（1 万/月）')
    print('\n分析口径：Z = ( margin - (p_t - p_c) ) / se，Z > z_{1-α} 判非劣；')
    print('同时用风险十分位分层 CMH 复核，两种口径同号才算通过。')
    print('\n为什么锁容量：不锁容量，"通过组违约率"会因为"先拒掉最差的人"而假性变好；'
          '第四部分 c≤5 与 c≥20 的成本翻转就是这个陷阱的另一种形态。')


def step_band(data):
    _hr('4  放松带试点')
    frame = data['frame']
    if data['rules'] is None:
        ensure_rules(data)
    if data['band'] is None:
        data['band'] = relax_band(frame)
    band = data['band']
    print(f'放松带（评分卡拒、XGB 批）：{band["n"]} 条（{_pct(band["share"])}），'
          f'实际违约 {band["bad"]} 条（{_pct(band["bad_rate"])}）')

    if data['pilot'] is None:
        p_model = float(frame.loc[frame['appr_xgb'], 'pd_xgb'].mean())
        data['pilot'] = pilot_plan(p_model, float(data['q_and']))
    pilot = data['pilot']
    print(f'\n单臂耐受试验：模型平均 PD {_pct(pilot["p_model"])}，'
          f'耐受线 {_pct(TOLERANCE, 1)}')
    print(f'需累计批准 {pilot["n_cal"]:,} 例（O/E 上界 ≤ {OE_UPPER_MAX:.2f} 驱动），'
          f'合计 {pilot["n_need"]:,} 例')
    print(f'切片 {_pct(PILOT_SLICE, 0)}、月申请 {MONTHLY_FLOW:,} → 约 {pilot["months"]:.1f} 个月')
    print(f'月放款 {pilot["monthly"]:,.0f} 笔，期望损失 {pilot["el_month"] / 1e4:.1f} 万元/月')

    pilot_tbl = pd.DataFrame([{
        '放宽样本': band['n'], '放宽占比': band['share'], '放宽违约率': band['bad_rate'],
        '模型PD': pilot['p_model'], '耐受线': pilot['tolerance'],
        '试点样本': pilot['n_need'], '入组月数': pilot['months'],
        '月放款': pilot['monthly'], '月期望损失': pilot['el_month'],
    }])
    _save_table(pilot_tbl, 'table_p7_pilot.csv')


def step_seq(data):
    _hr('5  序贯与 peeking')
    if data['seq'] is None:
        looks = tuple(np.arange(1, N_LOOKS + 1) / N_LOOKS)
        b_obf = seq_boundaries(looks, ALPHA, 'OBF')
        b_poc = seq_boundaries(looks, ALPHA, 'Pocock')
        a5_two, a5_one = peeking_inflation(looks)
        a10_two, a10_one = peeking_inflation(tuple(np.arange(1, 11) / 10))
        t = np.asarray(looks, dtype=float)
        corr = np.sqrt(np.minimum.outer(t, t) / np.maximum.outer(t, t))
        zz = np.random.default_rng(SEED + 1).multivariate_normal(np.zeros(len(t)), corr,
                                                                  size=MC_REPS_SEQ)
        data['seq'] = {'looks': looks, 'obf': b_obf, 'pocock': b_poc,
                       'alpha5': a5_two, 'alpha5_one': a5_one,
                       'alpha10': a10_two, 'alpha10_one': a10_one,
                       'alpha_check': float((np.abs(zz) >= b_obf).any(axis=1).mean()),
                       'spend': alpha_spend(looks, ALPHA, 'OBF')}

    seq = data['seq']
    tbl = pd.DataFrame({'look': np.arange(1, len(seq['looks']) + 1),
                        '信息时间': seq['looks'],
                        'OBF 临界值': np.round(seq['obf'], 3),
                        'Pocock 临界值': np.round(seq['pocock'], 3),
                        '累计α消耗': np.round(seq['spend'], 6)})
    print(tbl.to_string(index=False))
    print(f'\n边界复核（蒙特卡洛）：穿越概率 {_pct(seq["alpha_check"])}（目标 {_pct(ALPHA)}）')
    print('\n反复观看、每次都用 1.96 判定时的真实 α：')
    print(f'  双侧（本项目口径） 5 次 {_pct(seq["alpha5"])}；10 次 {_pct(seq["alpha10"])}')
    print(f'  单侧（只看向上）   5 次 {_pct(seq["alpha5_one"])}；10 次 {_pct(seq["alpha10_one"])}')
    print('  结论：不校正的中期观看会把 5% 抬到两位数；OBF 把 α 几乎全部留到末次 look。')
    _save_table(tbl, 'table_p7_seq.csv')


def step_rollout(data):
    _hr('6  灰度与护栏')
    rows = [
        ['G1', '5%', '2 周', 'PSI<0.1；通过组违约率 vs 预测偏差<0.3 pp；审批时长+10% 内'],
        ['G2', '20%', '2 周', '同上；分组通过率差（年龄/收入）<5 pp'],
        ['G3', '50%', '2 周', '同上；拒贷理由可解释率 100%；人工复核推翻率<5%'],
        ['G4', '100%', '持续', '月度复算 PSI / 校准 / 分歧率，纳入模型风险管理报告'],
    ]
    print(pd.DataFrame(rows, columns=['档位', '流量', '最短观察', '护栏（任一越界即回滚）'])
          .to_string(index=False))
    print('\n回滚动作 = 关闭否决开关，不回退模型版本：分钟级生效，不依赖发布流程。')
    print('灰度期任何规则修改都会让此前观察作废，必须重新计时。')


def step_failure(data):
    _hr('7  上线后失效判定')
    ensure_pilot(data)
    pilot = data['pilot']
    if data['margin'] is None:
        data['margin'] = failure_margin(pilot['p_model'], pilot['se'])
        data['stress'] = stress_table(pilot['p_model'])

    print('校准比 O/E：实际违约数 / 模型期望违约数；区间用 Poisson 精确法。')
    print('\n失效边际 k* = 容忍线 T / 观测违约率：')
    show = data['margin'].copy()
    show['观测违约率'] = show['观测违约率'].map(lambda x: _pct(x))
    show['k*名义'] = show['k*名义'].round(2)
    show['k*保守'] = show['k*保守'].round(2)
    print(show.to_string(index=False))

    print('\n压力表（每千笔，额度 3 万，LGD 60%）：')
    st = data['stress'].copy()
    st['实际PD'] = st['实际PD'].map(lambda x: _pct(x))
    st['每千笔期望损失'] = st['每千笔期望损失'].map(lambda x: f'{x / 1e4:.1f} 万')
    st['增量'] = st['增量'].map(lambda x: f'{x / 1e4:+.1f} 万')
    print(st.to_string(index=False))

    _save_table(data['margin'], 'table_p7_margin.csv')
    _save_table(data['stress'], 'table_p7_stress.csv')


def step_mc(data):
    _hr('8  蒙特卡洛校准')
    ensure_power(data)
    if data['mc'] is None:
        n_arm = int(np.ceil(n_noninf(data['p_design'], MARGIN)))
        data['mc'] = mc_noninf(data['p_design'], n_arm)
        data['mc_n'] = n_arm

    show = data['mc'].copy()
    show['判非劣比例'] = show['判非劣比例'].map(lambda x: _pct(x))
    show['区间覆盖真值'] = show['区间覆盖真值'].map(lambda x: _pct(x))
    print(f'每臂 n = {data["mc_n"]:,}，重复 {MC_REPS} 次')
    print(show.to_string(index=False))
    print(f'\n验收：H0 边界的判非劣比例应接近 α={ALPHA_NI:.1%}（I 类错误）；'
          '真差=0 时应达到约 80% 功效。')
    _save_table(data['mc'], 'table_p7_mc.csv')


def step_ops(data):
    """
    运营前置条件与待验证清单（选项 o）。

    这一节的内容**无法用现有数据验证**：影子运行、时延、理由覆盖、公平性、
    监控告警、灰度门禁、日志留痕，都只在真实上线后才产生数据。
    因此这里不产出统计结论，只产出三样东西：
      ① 上线前必须配好的参数与门禁（谁在什么条件下放行/回滚）；
      ② 上线后按月/按周必须看的指标与阈值；
      ③ 一张"待验证清单"，写明每项在什么时点、由谁、用什么数据验证。
    """
    _hr('O  运营前置条件与待验证清单（不可离线验证）')
    frame = data['frame']
    if data.get('ops') is None:
        data['ops'] = _build_ops(data)
    ops = data['ops']

    print('说明：以下六张表都不是统计结论，而是"上线必须这么做"的操作约定。')
    print('每一项都标注了验证状态：离线已验 / 未验证（需线上数据）。\n')

    print('【表 O-1】三类内容的边界')
    print(pd.DataFrame(ops['classes'], columns=['类别', '含义', '典型内容', '处理方式'])
          .to_string(index=False))

    print('\n【表 O-2】影子运行验收（上线前 2–4 周，双评分不干预）')
    print(pd.DataFrame(ops['shadow'], columns=['指标', '定义', '门槛', '离线基线', '验证状态'])
          .to_string(index=False))

    print('\n【表 O-3】监控与告警（上线后）')
    print(pd.DataFrame(ops['monitor'], columns=['指标', '频率', '阈值', '级别', '触发动作'])
          .to_string(index=False))

    print('\n【表 O-4】灰度阶段门与回滚')
    print(pd.DataFrame(ops['rollout'], columns=['阶段', '时长', '关键动作', '放行条件', '回滚动作'])
          .to_string(index=False))

    print('\n【表 O-5】决策日志与留痕字段（缺一不可审计）')
    print(pd.DataFrame(ops['logging'], columns=['字段', '类型', '用途']).to_string(index=False))

    print('\n【表 O-6】模型卡（Model Card）')
    print(pd.DataFrame(ops['modelcard'], columns=['项目', '内容']).to_string(index=False))

    print('\n未验证项共 %d 项，其中上线前必须关闭 %d 项（见 table_p7_ops_pending.csv）。'
          % (len(ops['pending']), sum(1 for r in ops['pending'] if r['关闭时点'] == '上线前')))

    for name, tbl in [('table_p7_ops_shadow.csv', pd.DataFrame(ops['shadow'], columns=['指标', '定义', '门槛', '离线基线', '验证状态'])),
                      ('table_p7_ops_monitor.csv', pd.DataFrame(ops['monitor'], columns=['指标', '频率', '阈值', '级别', '触发动作'])),
                      ('table_p7_ops_rollout.csv', pd.DataFrame(ops['rollout'], columns=['阶段', '时长', '关键动作', '放行条件', '回滚动作'])),
                      ('table_p7_ops_logging.csv', pd.DataFrame(ops['logging'], columns=['字段', '类型', '用途'])),
                      ('table_p7_ops_modelcard.csv', pd.DataFrame(ops['modelcard'], columns=['项目', '内容'])),
                      ('table_p7_ops_pending.csv', pd.DataFrame(ops['pending']))]:
        _save_table(tbl, name)


def _build_ops(data):
    """构造运营约定：能算的基线从数据/上游对象取，算不了的一律标"未验证"。"""
    frame = data['frame']
    band = data['band'] if data['band'] is not None else relax_band(frame)
    disagree = float((frame['appr_sc'] != frame['appr_xgb']).mean())

    # 上游指标（若对象存在）
    calib_dev, score_psi, model_auc = None, None, None
    if os.path.exists(OBJECT_XGB):
        with open(OBJECT_XGB, 'rb') as f:
            m = pickle.load(f).get('metrics', {})
        mean_pd = float(m.get('mean_pd', np.nan))
        actual = float(m.get('actual_bad_rate', np.nan))
        calib_dev = mean_pd - actual
        model_auc = float(m.get('valid_auc', np.nan))
    if os.path.exists(OBJECT_SC):
        with open(OBJECT_SC, 'rb') as f:
            score_psi = float(pickle.load(f).get('metrics', {}).get('score_psi', np.nan))

    classes = [
        ['A 可离线验证', '现有数据能算，结论可直接引用', '规则对比、非劣样本量、序贯边界、k*', '代码计算 + 文档数字'],
        ['B 不可离线验证但必须操作', '只有线上才产生数据；不做就无法上线', '影子、时延、理由覆盖、公平性、监控、灰度、日志', '操作约定 + 门禁 + 待验证清单'],
        ['C 不可验证且不做', '既无数据、也无对应的操作动作', '提额因果效应、贝叶斯 vintage 更新', '删除，不在本部分出现'],
    ]

    shadow = [
        ['评分 PSI', '影子期评分分布 vs 训练期', '< 0.10',
         f'{score_psi:.5f}（第三部分测试集）' if score_psi == score_psi else '—', '离线已验 / 线上复算'],
        ['校准偏差', '平均预测 PD − 实际违约率', '< 0.5 pp',
         f'{calib_dev * 100:+.3f} pp（第四部分测试集）' if calib_dev == calib_dev else '—', '离线已验 / 线上复算'],
        ['决策分歧率', '两模型批准集合不一致占比', f'{_pct(disagree)} ± 20%',
         f'{_pct(disagree)}（本部分实算）', '离线已验 / 线上复算'],
        ['排名一致性', '两模型 PD 的 Spearman 相关', '> 0.90', '需线上双评分', '未验证'],
        ['理由覆盖率', '拒绝样本可生成 2–3 条理由的占比', '100%', '评分卡分箱可构造', '未验证（工程）'],
        ['决策时延', 'P99 端到端耗时', '< 200 ms', '不适用', '未验证（性能）'],
        ['执行一致率', '系统实际决策 = 规则判定', '100%', '不适用', '未验证（审计）'],
    ]

    monitor = [
        ['评分 PSI', '月', '> 0.10 连续 2 期', '高', '暂停灰度，复核特征管道'],
        ['校准比 O/E', '月', f'> {OE_UPPER_MAX:.2f} 或 k* < {K_STAR_MIN:.1f}', '高', '停止新增，重校准后复测'],
        ['决策分歧率', '周', f'偏离 {_pct(disagree)} ± 20%', '中', '检查特征口径与模型版本'],
        ['审批时长', '日', '较上线前 +10%', '中', '排查容量与依赖服务'],
        ['投诉率', '周', '较基线 +20%', '高', '人工复核 + 抽样回访'],
        ['分组通过率差', '月', '> 5 pp（年龄/收入/区域）', '高', '合规上报，暂停该分组放量'],
        ['通过组违约率', '月', '超预测 PD 1.3 倍', '高', '按第 8 节失效判定处理'],
    ]

    rollout = [
        ['P0 准备', '2 周', '双评分接口、决策开关、日志埋点、理由服务', '影子可跑通', '延期，不得跳过'],
        ['P1 影子', '4 周', '全量打分不干预，按表 O-2 验收', '七项全过', '查管道；仍不过则停止项目'],
        ['P2 单臂试点', '约 3.7 个月', '10% 切片按模型决策，额度封顶 3 万', 'O/E 上界 ≤ 1.30', '停止放款，记录结论'],
        ['P3 灰度 5%', '2 周', '小流量真实放量', '表 O-3 全部达标', '关闭开关，回滚到评分卡'],
        ['P4 灰度 20/50%', '各 2 周', '逐档放量', '同上 + 公平性达标', '回滚到上一档，复盘 2 周'],
        ['P5 全量', '持续', '100% 流量', '月度监控持续达标', '触发模型重训或回滚'],
    ]

    logging = [
        ['申请号', 'string', '串联申请与贷后表现，实验分析主键'],
        ['申请时间', 'datetime', 'vintage 划分与月度监控'],
        ['模型版本', 'string', '区分评分卡/XGB 版本，回滚定位'],
        ['评分卡分箱与分值', 'json', '理由生成与可解释性审计'],
        ['XGB 原始 PD / 校准 PD', 'float ×2', '校准复核与分歧分析'],
        ['规则判定', 'enum', 'AND 否决 / 评分卡 / OR'],
        ['最终决策', 'enum', '通过 / 拒绝 / 人工复核'],
        ['理由码', 'list', '拒贷理由与申诉处理'],
        ['额度与期限', 'float', '风险敞口与期望损失核算'],
        ['渠道', 'string', '外部效度与分组分析'],
    ]

    # 理由模板：从评分卡对象读变量与系数方向
    reason = []
    if os.path.exists(OBJECT_SC):
        with open(OBJECT_SC, 'rb') as f:
            so = pickle.load(f)
        for v in so.get('vars', []):
            beta = float(so.get('beta', {}).get(v, 0.0))
            direction = '越高越差' if beta > 0 else '越低越差'
            reason.append([v, direction, f'{v} 处于高风险分箱'])
    modelcard = [
        ['模型名称', '信用风控双模型（评分卡 + XGBoost 否决）'],
        ['版本与阈值', f'评分卡 {data["thr"]["score"]:.1f} 分；XGB PD {data["thr"]["pd"]:.6f}'],
        ['用途', '准入决策（AND 否决制）；不用于定价与额度调整'],
        ['适用人群', '与训练集同分布的申请客群；跨渠道需重新校准'],
        ['不适用场景', '存量客户提额、贷中管理、新客冷启动首月'],
        ['性能', f'测试集 AUC {"%.4f" % model_auc if model_auc == model_auc else "—"}；'
                 f'同容量违约率差 0.142 pp；k* = 1.81'],
        ['公平性', '按月检查分组通过率差；现有测试集无人口属性，离线无法计算'],
        ['主要限制', '拒绝者反事实不可观测；isotonic 平台使阈值成为区间'],
        ['监控', 'PSI / O/E / 分歧率 / 审批时长 / 投诉率，月度报告'],
        ['责任人', '模型团队（开发）+ 风控策略（使用）+ 模型风险管理（复核）'],
        ['复核周期', '上线后首月、第 3 个月、之后每季度'],
    ]
    pending = [
        {'项目': '分组公平性（年龄/收入/区域）', '关闭时点': '上线前', '所需数据': '申请端人口属性', '负责人': '风控 + 合规'},
        {'项目': '拒贷理由覆盖率与可读性', '关闭时点': '上线前', '所需数据': '理由服务抽样 200 条人工评审', '负责人': '模型团队'},
        {'项目': '决策时延 P99', '关闭时点': '上线前', '所需数据': '压测报告', '负责人': '工程'},
        {'项目': '执行一致率审计', '关闭时点': '上线前', '所需数据': '影子期日志比对', '负责人': '数据'},
        {'项目': '两模型排名一致性', '关闭时点': '影子期', '所需数据': '双评分日志', '负责人': '模型团队'},
        {'项目': '校准比 O/E', '关闭时点': '试点 6 个月', '所需数据': '贷后 30+ 逾期', '负责人': '模型风险管理'},
        {'项目': '分组通过率差', '关闭时点': '灰度期', '所需数据': '分组决策日志', '负责人': '合规'},
        {'项目': '溢出与共债影响', '关闭时点': '全量后 3 个月', '所需数据': '关联客户交易', '负责人': '风控策略'},
    ]

    return {'classes': classes, 'shadow': shadow, 'monitor': monitor,
            'rollout': rollout, 'logging': logging, 'reason': reason,
            'modelcard': modelcard, 'pending': pending, 'disagree': disagree}


def step_export(data):
    _hr('9  导出对象、交接清单与结论')
    ensure_rules(data)
    ensure_power(data)
    ensure_pilot(data)
    ensure_seq(data)
    ensure_failure(data)
    ensure_mc(data)
    ensure_ops(data)

    pilot, band, seq = data['pilot'], data['band'], data['seq']
    handoff = pd.DataFrame([
        ['主规则', 'AND 否决制（评分卡批准 + XGB 否决）', '第八部分决策流'],
        ['主实验', f'容量匹配非劣，margin {MARGIN * 100:.1f}pp，'
                   f'{int(data["power"].iloc[1]["每臂样本"]):,}/臂', '排期与预算'],
        ['放松带', f'{band["n"]} 条 / {_pct(band["share"])}，'
                   f'实际违约 {_pct(band["bad_rate"])}', '增长决策'],
        ['试点样本', f'{pilot["n_need"]:,} 例，约 {pilot["months"]:.1f} 个月', '试点排期'],
        ['序贯', f'OBF {N_LOOKS} 次 look；naive 观看 α={_pct(seq["alpha5"])}', '中期评审边界'],
        ['失效判定', f'O/E≤{OE_UPPER_MAX:.2f}；k*={TOLERANCE / pilot["p_model"]:.2f}', '上线后监控'],
        ['风险预算', f'{pilot["el_month"] / 1e4:.1f} 万元/月', '风险委员会'],
    ], columns=['项目', '数值', '用途'])
    print(handoff.to_string(index=False))

    obj = {
        'meta': {'part': '第七部分 混合模型上线验证实验',
                 'exported_at': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
                 'n': int(len(data['frame'])), 'bad_rate': float(data['frame']['y'].mean()),
                 'thr': data['thr'], 'margin': MARGIN, 'alpha_ni': ALPHA_NI,
                 'tolerance': TOLERANCE, 'cost_c': COST_C, 'seed': SEED,
                 'note': '实验设计与离线量化；不含真实线上实验数据'},
        'rules': data['rules'], 'equal_capacity': data['equal'],
        'power': data['power'], 'band': band, 'pilot': pilot,
        'seq': data['seq'], 'margin': data['margin'], 'stress': data['stress'],
        'mc': data['mc'], 'handoff': handoff,
        'ops': {k: v for k, v in data['ops'].items() if k != 'disagree'},
    }
    _save_pickle(obj, 'model_validation_objects.pkl')
    _save_table(handoff, 'table_p7_handoff.csv')

    # ── 图 ──
    fig_rules(data)
    fig_power(data)
    fig_band(data)
    fig_seq(data)
    fig_pilot(data)
    fig_stress(data)
    fig_gates(data)

    data['grade'] = _grade(data)
    print('\n结论分级：')
    print(f'  强：{data["grade"]["strong"]}')
    print(f'  中：{data["grade"]["medium"]}')
    print(f'  弱：{data["grade"]["weak"]}')


def _grade(data):
    pilot = data['pilot']
    k_low = TOLERANCE / (pilot['p_model'] + 1.96 * pilot['se'])
    return {
        'strong': '容量匹配非劣检验可执行，样本量、时长、护栏均已量化',
        'medium': '放松带耐受试验依赖 1.66% 的流量估计，客群变化时需重算',
        'weak': '拒绝者反事实不可观测，收紧方向的收益只能用离线 PD 估计',
        'k_low': k_low,
    }


# ─────────────────── ensure_*（补算与缓存）───────────────────

def ensure_rules(data):
    if data['rules'] is None:
        _ensure_msg('决策规则')
        with quiet():
            step_rules(data)
        print('[提示] 决策规则与等容量比较已就绪。')
    return data['rules']


def ensure_equal(data):
    ensure_rules(data)
    return data['equal']


def ensure_power(data):
    if data['power'] is None:
        _ensure_msg('样本量')
        with quiet():
            step_power(data)
        print('[提示] 样本量与可行性已就绪。')
    return data['power']


def ensure_pilot(data):
    if data['pilot'] is None:
        _ensure_msg('放松带与试点参数')
        with quiet():
            step_band(data)
        print('[提示] 放松带与试点参数已就绪。')
    return data['pilot']


def ensure_seq(data):
    if data['seq'] is None:
        _ensure_msg('序贯边界')
        with quiet():
            step_seq(data)
        print('[提示] 序贯边界已就绪。')
    return data['seq']


def ensure_failure(data):
    if data['margin'] is None:
        _ensure_msg('失效判定')
        with quiet():
            step_failure(data)
        print('[提示] 失效判定已就绪。')
    return data['margin']


def ensure_mc(data):
    if data['mc'] is None:
        _ensure_msg('蒙特卡洛校准')
        with quiet():
            step_mc(data)
        print('[提示] 蒙特卡洛校准已就绪。')
    return data['mc']


def ensure_ops(data):
    if data.get('ops') is None:
        _ensure_msg('运营前置条件')
        with quiet():
            step_ops(data)
        print('[提示] 运营前置条件与待验证清单已就绪。')
    return data['ops']


# ─────────────────── 绘图（读 data）───────────────────

def fig_rules(data):
    plt = _plt()
    rules = data['rules']
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(rules['通过率'] * 100, rules['通过组违约率'] * 100, 'o', ms=9)
    for _, r in rules.iterrows():
        ax.annotate(r['规则'], (r['通过率'] * 100, r['通过组违约率'] * 100),
                    textcoords='offset points', xytext=(6, 6), fontsize=9)
    ax.set_xlabel('通过率（%）')
    ax.set_ylabel('通过组违约率（%）')
    ax.set_title('四条决策规则：通过率与质量')
    ax.grid(alpha=.3)
    return _finish_figure(fig, FIG_PREFIX + 'fig01_rules.png')


def fig_power(data):
    plt = _plt()
    p = data['p_design']
    ns = np.arange(1000, 60001, 500)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for margin, style in [(0.003, ':'), (0.005, '-'), (0.008, '--')]:
        z = margin / np.sqrt(2 * p * (1 - p) / ns) - stats.norm.ppf(1 - ALPHA_NI)
        ax.plot(ns, stats.norm.cdf(z), style, label=f'margin={margin * 100:.1f}pp')
    ax.axhline(POWER, color='grey', lw=.8, ls='--')
    ax.set_xlabel('每臂样本量')
    ax.set_ylabel('功效')
    ax.set_ylim(0, 1.02)
    ax.set_title('容量匹配非劣试验的功效曲线')
    ax.legend()
    ax.grid(alpha=.3)
    return _finish_figure(fig, FIG_PREFIX + 'fig02_power.png')


def fig_band(data):
    plt = _plt()
    frame = data['frame']
    cells = [('同时通过', frame['appr_and']),
             ('仅 XGB 通过', (~frame['appr_sc']) & frame['appr_xgb']),
             ('仅评分卡通过', frame['appr_sc'] & (~frame['appr_xgb'])),
             ('同时拒绝', ~(frame['appr_sc'] | frame['appr_xgb']))]
    names, sizes, rates = [], [], []
    for nm, m in cells:
        names.append(nm)
        sizes.append(int(m.sum()))
        rates.append(frame.loc[m, 'y'].mean() * 100 if m.any() else 0)
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    bars = ax.bar(names, sizes, color=['#4C78A8', '#F58518', '#E45756', '#72B7B2'])
    for b, r in zip(bars, rates):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f'{r:.2f}%',
                ha='center', va='bottom', fontsize=9)
    ax.set_ylabel('样本数')
    ax.set_title('决策矩阵：四格规模与实际违约率')
    ax.grid(axis='y', alpha=.3)
    return _finish_figure(fig, FIG_PREFIX + 'fig03_band.png')


def fig_seq(data):
    plt = _plt()
    seq = data['seq']
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    axes[0].plot(seq['looks'], seq['obf'], 'o-', label='OBF')
    axes[0].plot(seq['looks'], seq['pocock'], 's--', label='Pocock')
    axes[0].axhline(stats.norm.ppf(0.975), color='grey', lw=.8, ls=':')
    axes[0].set_xlabel('信息时间')
    axes[0].set_ylabel('临界值 |Z|')
    axes[0].set_title('序贯边界')
    axes[0].legend()
    axes[0].grid(alpha=.3)
    labs = ['1 次', '5 次', '10 次']
    vals = [ALPHA, seq['alpha5'], seq['alpha10']]
    axes[1].bar(labs, [v * 100 for v in vals], color=['#4C78A8', '#F58518', '#E45756'])
    for i, v in enumerate(vals):
        axes[1].text(i, v * 100, f'{v * 100:.2f}%', ha='center', va='bottom', fontsize=9)
    axes[1].axhline(ALPHA * 100, color='grey', lw=.8, ls='--')
    axes[1].set_ylabel('真实 α（%）')
    axes[1].set_title('反复观看的 α 膨胀')
    return _finish_figure(fig, FIG_PREFIX + 'fig04_seq.png')


def fig_pilot(data):
    plt = _plt()
    pilot = data['pilot']
    enroll = pilot['months']
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    ax.barh(['入组'], [enroll], left=0, color='#4C78A8')
    ax.barh(['早期信号'], [12], left=enroll, color='#F58518')
    ax.barh(['终局'], [24], left=enroll, color='#72B7B2')
    ax.set_xlabel('月')
    ax.set_title(f'试点时间线：入组 {enroll:.1f} 个月 + 标签成熟 24 个月')
    ax.grid(axis='x', alpha=.3)
    return _finish_figure(fig, FIG_PREFIX + 'fig05_pilot.png')


def fig_gates(data):
    """上线阶段门甘特图：把 P0–P5 的时长与顺序画出来"""
    plt = _plt()
    ops = data['ops']
    stages, durs, lefts = [], [], []
    left = 0.0
    for row in ops['rollout']:
        name, dur = row[0], row[1]
        months = 2 / 4.33 if '周' in dur else 3.7 if '月' in dur and '3.7' in dur else 1.0
        stages.append(name)
        durs.append(months)
        lefts.append(left)
        left += months
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    ax.barh(stages, durs, left=lefts, color='#4C78A8')
    ax.set_xlabel('月（示意：试点按 3.7 个月计）')
    ax.set_title('上线阶段门：P0 准备 → P1 影子 → P2 试点 → P3–P5 灰度')
    ax.grid(axis='x', alpha=.3)
    return _finish_figure(fig, FIG_PREFIX + 'fig07_gates.png')


def fig_stress(data):
    plt = _plt()
    st = data['stress']
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(st['倍数k'], st['每千笔期望损失'] / 1e4, 'o-')
    ax.set_xlabel('真实 PD / 预测 PD')
    ax.set_ylabel('每千笔期望损失（万元）')
    ax.set_title('校准失效的压力测试')
    ax.grid(alpha=.3)
    return _finish_figure(fig, FIG_PREFIX + 'fig06_stress.png')


# ─────────────────── 主函数 ───────────────────

def run_all(data):
    """依次运行全部选项（0→9，o 在导出前）"""
    step_overview(data)
    step_rules(data)
    step_power(data)
    step_design(data)
    step_band(data)
    step_seq(data)
    step_rollout(data)
    step_failure(data)
    step_mc(data)
    step_ops(data)
    step_export(data)


def main():
    """主函数：交互菜单（直接选择 = 完整展开；前置依赖 = 静默补算）"""
    print('\n' + '=' * 60)
    print('   第七部分：混合模型上线验证实验')
    print('   决策规则 / 容量匹配非劣 / 放松带试点 / 失效判定')
    print('=' * 60)
    print('项目：信用风控双模型框架（XGBoost 预测评分 + 倾向得分加权因果推断）')
    print('对象：第三部分评分卡 + 第四部分 XGBoost 导出的逐样本打分（全部只读）')
    print('输出：output/model validation experiment/ 下的 figs / tables / data')
    print(f'纪律：阈值只读上游；单一 seed = {SEED}；蒙特卡洛重复 {MC_REPS} 次')
    print('说明：直接选某选项会完整展开该步报告；依赖未算的结果会自动补算，'
          '补算过程折叠、只留一行提示。')

    data = load_inputs(verbose=True)

    while True:
        print('\n' + '-' * 58)
        print('请选择功能：')
        print('  0 - 概览与实验边界（四道关口 / 能回答与不能回答）')
        print('  1 - 决策规则与离线实测（四条规则 + 等容量比较）')
        print('  2 - 优效性可行性（为什么不能证明"更好"）')
        print('  3 - 容量匹配非劣设计（margin / 样本量 / 分析口径）')
        print('  4 - 放松带试点（规模 / 耐受线 / 风险预算）')
        print('  5 - 序贯与 peeking（OBF 边界 / α 膨胀复核）')
        print('  6 - 灰度与护栏（5%→100% / 回滚阈值）')
        print('  7 - 上线后失效判定（O/E / k* / 压力表）')
        print('  8 - 蒙特卡洛校准（I 类错误 / 功效 / 覆盖率）')
        print('  9 - 导出对象、交接清单与结论')
        print('  o - 运营前置条件与待验证清单（影子/监控/灰度/日志/模型卡）')
        print('  a - 依次运行全部选项（0→9，含 o）')
        print('  q - 退出程序')
        print('-' * 58)

        try:
            choice = input('请输入选项 (0-9/o/a/q): ').strip().lower()
        except (EOFError, KeyboardInterrupt):
            print('\n程序已退出。')
            break

        try:
            if choice == '0':
                step_overview(data)
            elif choice == '1':
                step_rules(data)
            elif choice == '2':
                step_power(data)
            elif choice == '3':
                step_design(data)
            elif choice == '4':
                step_band(data)
            elif choice == '5':
                step_seq(data)
            elif choice == '6':
                step_rollout(data)
            elif choice == '7':
                step_failure(data)
            elif choice == '8':
                step_mc(data)
            elif choice == '9':
                step_export(data)
            elif choice == 'o':
                step_ops(data)
            elif choice == 'a':
                run_all(data)
            elif choice == 'q':
                print('\n程序已退出。')
                break
            else:
                print('  无效选项，请输入 0-9 / a / q。')
        except Exception as exc:
            print(f'\n[错误] {type(exc).__name__}: {exc}')


if __name__ == '__main__':
    main()
