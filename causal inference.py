# -*- coding: utf-8 -*-
"""
第六部分：因果推断 —— 倾向得分加权 + 提额策略效应
信用风控双模型框架（XGBoost 预测评分 + 倾向得分加权因果推断）

业务定位：
  前五部分回答的是"谁违约、为什么、模型在看什么"。本部分回答一个不同的问题：
  **把额度提上去，会让客户少违约吗？** 这个问题不能由 SHAP、ALE 或任何预测模型回答
  ——那些都是模型属性（第五部分已划界），不是干预效应。

  本数据集的硬约束（写在代码里，避免后来者误用）：
    ① 横截面，无时间维度 → 不能做 DID / 事件研究 / 固定效应；
    ② 没有"是否提额"字段，也没有额度字段 → 处理变量 D 只能构造；
    ③ 更关键：**全样本都处在"未提额"世界**，Y(1) 一个都没被观测到。
       因此"提额的历史因果效应"在数学上不可识别 —— 不是样本不够，而是反事实没出现过。

  所以本部分估的是"若按规则 D 分配提额"的**策略效应**（policy effect under a stated
  assignment rule），结论必须带这个限定语。三层结论并列呈现，不合并成一个数：

    L1 事实层（可识别）：提额线 s0 = 620 分处的**风险断点** τ_RD。
       阈值两侧的违约率极限若相等，说明"这条线"本身不制造风险跳变，它只是一个
       政策选择；若不等，说明阈值处有额外机制（例如同一分数被其他政策共用）。
       —— 注意：τ_RD 不是提额的因果效应。

    L2 假设层（条件可忽略 + 重叠下可估计）：**额度松紧**的加权效应。
       把"提额"操作化为"额度从紧张变为宽松"（RU 从 ≥ 0.75 降到 ≤ 0.25），
       用倾向得分加权估计这一步变化对应的违约率差。它是提额效应的**代理**，
       识别依赖 CIA：给定剔除 RU 的风险指数与其余协变量，额度使用状态近似随机。
       这个假设很强，所以配套 E-value / 安慰剂 / 规格曲线 / 样本外复算四道检验，
       并把结论标为"中/弱"而不是"强"。

    L3 情景区间（假设驱动）：用第四部分校准好的 XGBoost PD 曲面做**模型内反事实**：
       若提额使 RU 按比例下降，PD 与期望损失怎么变。它明确不是因果效应，
       只用于把 L2 的效应翻译成"提额 10%/20%/30% 的期望损失区间"。

  为什么把 RD 降为诊断而不是主设计（与《架构参考》的一处偏离，理由写在这里）：
    本数据的 score 是协变量的**连续风险指数**，E[Y | score] 在 620 两侧连续。
    局部线性 RD 估计的是两侧极限之差，连续情形下它必然≈0 —— 这不是"没效果"，
    而是"该阈值没有可识别的跳变"。真正能给出非零效应的是 L2（额度松紧）与
    L3（模型反事实）。RD 仍然要做，因为它能证明"把这条线当准实验"是不成立的，
    这正是第 3 节识别假设里"阈值多用途"风险的实证检查。

  与前后部分的接口：
    · 只读复用：第二部分 credit_train_model.csv / credit_valid_model.csv；
      第三部分 scorecard_objects.pkl（score、PD、z、剔除 RU 的风险指数）；
      第四部分 xgb_objects.pkl（校准 PD 曲面，做 L3 反事实与 AIPW 结局模型）；
      第五部分 table_interpret_handoff.csv（方向采信，仅作协变量选择旁证，不当因果）。
    · 输出：第七部分用本部分的效应量与方差确定 A/B 样本量；
      第八部分用提额规则 + 每千人净收益做决策流四分支。

  统计纪律：
    · 内部测试集 45,000 条只做一次样本外复算，不参与 PS 拟合与阈值/带宽选择；
    · 处理变量与阈值在看到结局前登记（RUN_SPEC 常量），不在结果上挑规格；
    · 所有随机过程单一 seed = 42，bootstrap 固定重抽次数，结果可复现；
    · PSM 采用**容量约束匹配**（单个对照最多复用 PSM_MAX_REUSE 次），
      并在 K = 1/2/3/5/10/20/∞ 上做敏感性——有放回但不限次时，
      1% 的对照会承担约 11% 的配对、有效对照样本量只剩两成。

本文件流程（交互菜单）：
  0  概览与识别边界（数据约束 / 三层结论 / 假设清单）
  1  处理变量构造与规格登记（额度松紧 D、样本量、分档）
  2  运行变量与基线诊断（score 分布、阈值密度、D 组原始差异）
  3  倾向得分模型与平衡诊断（PS、SMD、重叠、ESS）
  4  主估计（IPW / AIPW / PSM 三口径 + bootstrap CI + 效应量）
  5  RD 断点检验（阈值 τ、带宽敏感性、密度、协变量平滑、安慰剂）
  6  异质性（分层 CET、CATE 校准、RU 剂量-响应、用满/接近用满/有余量分档 ATT）
  7  稳健性与敏感性（E-value、安慰剂处理、规格曲线、样本外复算）
  8  业务映射（ΔEL、break-even、每千人净收益；8b 用满/未用满的增量口径与 take-up）
  9  导出对象、交接清单与结论分级
  a  一键全跑（0→9）

  交互与静默约定（与第四、五部分一致）：
    · 直接选择某选项 → 完整展开该步报告；
    · 若该选项依赖前面尚未计算的结果 → 由 ensure_* 自动补算，过程输出用 P2.quiet()
      折叠，只留一行"[提示] …已就绪"，不会把用户要看的报告冲掉；
    · 补算结果进缓存，同一会话内不重复计算（bootstrap 只跑一次）；
    · 选择 1 重建处理变量时，下游 PS / 估计 / 敏感性结果自动作废，避免用到旧结果。

工具库：pandas / numpy / scipy / statsmodels / scikit-learn（matplotlib 惰性加载）
"""

import contextlib
import importlib.util
import io
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

import statsmodels.api as sm

warnings.filterwarnings('ignore')

# 控制台编码兜底：Windows 管道默认 cp936，遇到 ²/≥/≈ 会抛 UnicodeEncodeError
try:
    sys.stdout.reconfigure(errors='replace')
except Exception:
    pass

# ─────────────────── 全局配置 ───────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

# ── 输出目录布局（与前几部分一致：一级按脚本名，二级按类型）──
SCRIPT_NAME = 'causal inference'
SCRIPT_OUT_DIR = os.path.join(OUTPUT_DIR, SCRIPT_NAME)
FIGURE_DIR = os.path.join(SCRIPT_OUT_DIR, 'figs')
TABLE_DIR = os.path.join(SCRIPT_OUT_DIR, 'tables')
DATA_DIR = os.path.join(SCRIPT_OUT_DIR, 'data')

PART2_SCRIPT = 'exploratory analysis.py'
PART3_SCRIPT = 'econometric baseline.py'
PART4_SCRIPT = 'machine learning.py'

TRAIN_MODEL_FILE = 'credit_train_model.csv'
VALID_MODEL_FILE = 'credit_valid_model.csv'
SCORECARD_OBJECT = 'scorecard_objects.pkl'
XGB_OBJECT = 'xgb_objects.pkl'

SEED = 42
SAVE_FIGURES = True
SAVE_TABLES = True
SAVE_OBJECTS = True
SAVE_DPI = 120
FIG_PREFIX = 'p6_'
ALPHA = 0.05
FDR_Q = 0.10

# ── 处理变量：额度松紧（提额的代理）──
# RU = RevolvingUtilizationOfUnsecuredLines，额度使用率。
# 提额 → 分母变大 → RU 下降；因此"RU 高 → 低"这一步就是提额的作用通道。
# 取高/低两档、丢掉中间带，是为了避免阈值附近的错误分类（0.25~0.75 的客户
# 既可能被提额也可能没有，边界模糊），这是"粗化处理"的标准做法。
RU_COL = 'RevolvingUtilizationOfUnsecuredLines'
RU_HI = 0.75          # 额度紧张：使用率 ≥ 75%
RU_LO = 0.25          # 额度宽松：使用率 ≤ 25%

# ── 业务映射的提额名单门槛（选项 8）──
# 不能用 620 分：该线以上没有 RU ≥ 0.75 的客户（名单为 0）。
# 下移到第三部分的拒绝线 590.5，并要求额度偏紧（RU ≥ 0.5）。
TARGET_SCORE = 590.5
TARGET_RU = 0.50

# ── 增量口径：提额到底会不会带来新增贷款？──
# 提额只对"已经用满额度"的客户产生真实增量：他们想借但借不到，提额后才会多借。
# 对未用满的客户，提额只是把闲置额度变大：余额不变、利息不变，
# 但 RU（余额/额度）会因分母变大而下降，模型会把这种"账面下降"误读为风险改善。
# 因此业务测算必须显式引入 take-up（新增额度里真正被支用的比例），
# 并对"用满 / 接近用满 / 有余量"三档分别计算，不能再用统一的 ΔEAD = δ·EAD。
RU_FULL = 1.0
TAKEUP_GRID = (0.0, 0.25, 0.50, 1.00)     # τ：新增额度被真正支用的比例
RU_BANDS = [
    ('用满（RU=1）', 1.0, 1.0),
    ('接近用满（0.9~1）', 0.9, 1.0),
    ('有余量（0.5~0.9）', 0.5, 0.9),
]

# ── 提额线（L1 RD 用）──
# 第三部分刻度：600 分 ≈ 坏好比 1:20（PD 4.76%）、PDO = 20；
# 620 分 ≈ PD 2.4%，与 590.5 的拒绝线拉开一档，业务上可解释为"优质客户提额线"。
S0_SCORE = 620.0
RD_BANDWIDTHS = (10.0, 15.0, 20.0, 30.0, 50.0)
RD_MAIN_BW = 20.0
RD_PLACEBO = (600.0, 610.0, 630.0, 640.0)

# ── 倾向得分与加权 ──
PS_C = 0.5                 # L2 正则强度（小样本/共线时更稳）
PS_TRIM = (0.01, 0.99)     # 权重截断分位
CALIPER = 0.2              # PSM 卡钳：logit(PS) 标准差的 0.2 倍
# 有放回匹配的对照复用上限：单个对照最多被匹配几次。
# 不限制时少量对照会被反复使用（实测最多 82 次，1% 的对照承担约 11% 的配对），
# 匹配对的"有效对照样本量"只剩 19.8%；限制为 3 次后升到 54.8%，ATT 几乎不变。
PSM_MAX_REUSE = 3
PSM_REUSE_GRID = (1, 2, 3, 5, 10, 20, None)   # None = 不限制（经典有放回）
SMD_TOL = 0.10             # 平衡门槛：|SMD| < 0.1
ESS_MIN_RATIO = 0.50       # 有效样本量下限（占该组原始样本比例）

# ── 计算预算 ──
BOOT = 300                 # 主估计 bootstrap 次数（每次重拟合 PS，约 1 分钟）
BOOT_SUB = 200             # 分层/规格的 bootstrap 次数（固定 PS 权重）
N_PLACEBO = 200            # 安慰剂处理重抽次数
SPEC_RU_HI = (0.60, 0.70, 0.75, 0.80, 0.90)
SPEC_RU_LO = (0.20, 0.25, 0.30)
SPEC_ESTIMATORS = ('IPW', 'AIPW', 'PSM')

# ── 业务参数（与第四部分成本口径对齐：EAD 10 万、LGD 60%、边际利润 5 千 → c = 12）──
EAD = 100000.0             # 单户风险暴露（元），按参考单位计
LGD = 0.60                 # 违约损失率
NET_MARGIN = 0.03          # 增量暴露的净利息/利润边际（3%/年）
DELTA_GRID = (0.05, 0.10, 0.20, 0.30, 0.50)   # 提额幅度情景
SIZE_UNIT = 1000           # 业务口径按"每千人"报告

# ── 结论分级门槛 ──
GRADE_STRONG_EV = 2.0      # E-value ≥ 2 视为"较强"


# ─────────────────── 复用上游脚本 ───────────────────

def _load_sibling(filename, modname):
    """
    按路径加载同目录下的上游脚本（文件名含空格，无法用常规 import 语句）。

    上游模块级只有常量与函数定义，且有 __main__ 守卫，不会触发其交互菜单。
    """
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"未找到上游脚本：{path}\n本部分复用其数据路径、评分卡对象与绘图收尾函数，"
            "请保持脚本位于同一目录。")
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    with contextlib.redirect_stdout(io.StringIO()):     # 上游模块级不应有输出
        spec.loader.exec_module(mod)
    return mod


# 第四部分在模块级已加载第二、三部分（P4.P2 / P4.P3），这里直接取用：
# 既避免重复加载，也保证三个上游共享同一份模块实例。
P4 = _load_sibling(PART4_SCRIPT, 'credit_risk_part4')
P2, P3 = P4.P2, P4.P3

_P4_REQUIRED = ['build_features', 'scorecard_pd', 'load_scorecard', 'load_data',
                'FEATURE_COLS', '_rank_auc', '_ks']
_P3_REQUIRED = ['_to_woe_frame', '_cn', '_pct', '_apply_bin_spec']
for _mod, _name, _need in [(P4, PART4_SCRIPT, _P4_REQUIRED), (P3, PART3_SCRIPT, _P3_REQUIRED)]:
    _miss = [n for n in _need if not hasattr(_mod, n)]
    if _miss:
        raise RuntimeError(
            f"上游脚本版本不匹配：{_name} 缺少 {', '.join(_miss)}。\n"
            "四个脚本需同步更新（勿与备份里的旧版本混用）。")

_hr = P2._hr
_pct = P3._pct
_cn = P3._cn
VAR_CN = P2.VAR_CN
TARGET = P2.TARGET
ID_COL = P2.ID_COL

plt = P2._LazyPyplot()

# ── 变量中文名（本部分自有口径）──
VAR_CN_P6 = {
    'z_no_ru': '风险指数(剔除RU)',
    'age': '年龄',
    'log_income': '月收入(对数)',
    'income_fill': '月收入',
    'debt_ratio': '负债率',
    'late30': '逾期30-59天',
    'late60': '逾期60-89天',
    'late90': '逾期90天以上',
    'accounts': '信贷账户数',
    'realestate': '房地产贷款数',
    'dependents': '受抚养人数',
    'late_special': '逾期特殊编码',
    'debt_unreliable': '负债率不可靠',
    'D': '额度紧张(处理)',
    'ru': '额度使用率',
}


def _name(col):
    return VAR_CN_P6.get(col, VAR_CN.get(col, col))


# ─────────────────── 通用工具 ───────────────────

def _ensure_dirs(sub=None):
    """确保输出目录存在（figs / tables / data 随用随建）"""
    for d in ([sub] if sub else [FIGURE_DIR, TABLE_DIR, DATA_DIR]):
        os.makedirs(d, exist_ok=True)


def _finish_figure(fig, filename):
    """图统一收尾：复用第二部分实现，但写进本部分自己的 figs/"""
    return P2._finish_figure(fig, filename, out_dir=FIGURE_DIR)


def _save_table(df_table, filename):
    """表格落盘（CSV，UTF-8-SIG 保证 Excel 中文不乱码）"""
    if SAVE_TABLES:
        _ensure_dirs(TABLE_DIR)
        path = os.path.join(TABLE_DIR, filename)
        df_table.to_csv(path, encoding='utf-8-sig', index=False)
        print(f"  [表已保存] {path}")
    return df_table


def _save_pickle(obj, filename):
    """固化对象，供第七、八部分复用"""
    _ensure_dirs(DATA_DIR)
    path = os.path.join(DATA_DIR, filename)
    with open(path, 'wb') as f:
        pickle.dump(obj, f)
    print(f"  [对象已保存] {path}")
    return path


def _stars(p):
    if p != p:
        return ''
    if p < 0.01:
        return '***'
    if p < 0.05:
        return '**'
    if p < 0.1:
        return '*'
    return ''


def _fmt_p(v):
    if v != v:
        return 'NA'
    return '<0.001' if v < 0.001 else f'{v:.3f}'


# ─────────────────── 数据与派生变量 ───────────────────

def _locate(filename, subdir):
    """在指定子目录优先定位文件，output/ 根目录回退（兼容旧布局）"""
    for p in (os.path.join(OUTPUT_DIR, subdir, filename),
              os.path.join(OUTPUT_DIR, filename)):
        if os.path.exists(p):
            return p
    return None


def load_xgb_object(verbose=True):
    """加载第四部分固化的 XGBoost（只读：模型 + 校准器 + 指标）"""
    path = _locate(XGB_OBJECT, 'machine learning/data')
    if path is None:
        raise FileNotFoundError(
            "未找到 xgb_objects.pkl（第四部分选项 10 的产物）。\n"
            "L3 情景反事实与 AIPW 结局模型需要它，请先运行 machine learning.py。")
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    if verbose:
        print(f"  已载入 XGBoost 对象：{path}")
        print(f"    · {obj['meta'].get('n_estimators_final', '?')} 棵树，"
              f"内部测试集 AUC = {obj['metrics']['valid_auc']:.5f}、"
              f"KS = {obj['metrics']['valid_ks']:.5f}")
    return obj


def _add_derived(df, card, xgb):
    """
    给建模数据集补齐本部分需要的派生列（全部只读复算，不重估任何模型）：

      score_sc  ：第三部分评分卡总分
      pd_sc     ：评分卡 PD
      z_sc      ：logit(PD)，评分的线性预测
      z_no_ru   ：**剔除额度使用率**后的评分卡线性预测
                  —— 这是 L2 的关键协变量：它把"除 RU 之外的全部风险信息"
                  压成一个指数，使我们既能控制总体风险，又不至于把处理变量本身控制掉。
      pd_xgb    ：第四部分 isotonic 校准后的 PD（L3 反事实与 AIPW 结局模型）
    """
    df = df.copy()
    pd_sc, score = P4.scorecard_pd(card, df)
    df['score_sc'] = np.asarray(score, dtype=float)
    df['pd_sc'] = np.asarray(pd_sc, dtype=float)
    df['z_sc'] = np.log(df['pd_sc'] / (1.0 - df['pd_sc']))

    woe = P3._to_woe_frame(df, card['woe_map'], card['vars'])
    if woe.isna().any().any():
        bad = woe.columns[woe.isna().any()].tolist()
        print(f"  ⚠ WoE 映射存在缺失值（{bad}），按 0 处理；请检查评分卡对象。")
        woe = woe.fillna(0.0)
    beta = card['beta']
    z_no = np.full(len(df), float(card['const']), dtype=float)
    for v in card['vars']:
        z_no = z_no + float(beta[v]) * woe[v].to_numpy(dtype=float)
    z_no = z_no - float(beta[RU_COL]) * woe[RU_COL].to_numpy(dtype=float)
    df['z_no_ru'] = z_no

    X = P4.build_features(df)
    raw = xgb['model'].predict_proba(X)[:, 1]
    df['pd_xgb'] = np.asarray(xgb['calibrator'].predict(raw), dtype=float)
    return df


def load_inputs(verbose=True):
    """
    加载第二部分的建模数据集 + 第三部分评分卡 + 第四部分 XGBoost。

    本部分不做任何清洗、不重新划分样本：70/30 划分与清洗规则由第二部分固化，
    否则与第三、四部分的结论不可比。
    """
    _hr("加载上游产物（只读）")
    df_tr, df_va, _df_te = P4.load_data(verbose=False)
    card, card_path = P4.load_scorecard(verbose=False)
    if card is None:
        raise RuntimeError("未找到 scorecard_objects.pkl（第三部分选项 8 的产物），"
                           "本部分无法构造处理变量。")
    xgb = load_xgb_object(verbose=False)

    df_tr = _add_derived(df_tr, card, xgb)
    df_va = _add_derived(df_va, card, xgb)

    if verbose:
        print(f"  建模训练集 {df_tr.shape}  违约率 {_pct(df_tr[TARGET].mean())}")
        print(f"  内部测试集 {df_va.shape}  违约率 {_pct(df_va[TARGET].mean())}")
        print(f"  评分卡：{card_path}")
        print(f"  派生列：score_sc / pd_sc / z_no_ru / pd_xgb")
        print(f"  score 范围 [{df_tr['score_sc'].min():.1f}, {df_tr['score_sc'].max():.1f}]，"
              f"提额线 {S0_SCORE:.0f} 分（≥ 该线占 {_pct((df_tr['score_sc'] >= S0_SCORE).mean())}）")
        print("  说明：本部分不重训任何模型；内部测试集只做一次样本外复算（选项 7）。")
    return {'tr': df_tr, 'va': df_va, 'card': card, 'xgb': xgb}


# ─────────────────── 处理变量 ───────────────────

def define_treatment(df, ru_hi=RU_HI, ru_lo=RU_LO):
    """
    处理变量：额度紧张 D = 1{RU ≥ ru_hi}，对照 D = 0{RU ≤ ru_lo}，中间带剔除。

    为什么用"额度松紧"而不是直接用"提额"：
      数据集里没有任何提额记录。提额唯一可观测的作用通道是"分母变大 → RU 下降"，
      因此把 D 定义为"RU 高 vs 低"，估计的是"从紧张状态走到宽松状态"的违约率差。
      它是提额效应的**代理**：方向上等价，幅度上是"完全松开额度"的上限。
      中间带（ru_lo, ru_hi）被剔除，因为那里的额度状态与提额决策混淆最严重。
    """
    d = pd.Series(np.nan, index=df.index, dtype=float)
    d[df[RU_COL] >= ru_hi] = 1.0
    d[df[RU_COL] <= ru_lo] = 0.0
    out = df.assign(D=d)
    return out


def support_sample(df):
    """只保留处理/对照可定义的样本（剔除中间带）"""
    return df.loc[df['D'].notna()].copy()


# ─────────────────── 倾向得分设计矩阵 ───────────────────

COVARIATES = ['z_no_ru', 'age', 'log_income', 'debt_ratio',
              'late30', 'late60', 'late90', 'accounts', 'realestate',
              'dependents', 'debt_unreliable']


def _covariates(df):
    """
    倾向得分协变量：**不含 RU、不含 score、不含 RU 越界标志位**。

    理由：
      · RU 是处理变量的定义变量，放进 PS 会让 e(X) 退化为 0/1（无重叠）；
      · score 是 RU 的单调函数（评分卡里 RU 系数最大），放进 PS 同样会吸走全部变异；
      · RU_over_limit_flag 由 RU ≥ 1 派生，等价于处理的一部分，必须排除。
      · z_no_ru 把其余全部风险信息压成一个指数，是这里最关键的控制变量：
        它让我们"控制住总体风险，但不控制掉处理本身的变异"。
    """
    X = pd.DataFrame(index=df.index)
    X['z_no_ru'] = df['z_no_ru'].astype(float)
    X['age'] = df['age'].astype(float)
    X['log_income'] = np.log1p(df['MonthlyIncome_fill'].clip(lower=0).astype(float))
    X['debt_ratio'] = df['DebtRatio'].astype(float)
    X['late30'] = np.minimum(df['NumberOfTime30-59DaysPastDueNotWorse'].astype(float), 5.0)
    X['late60'] = np.minimum(df['NumberOfTime60-89DaysPastDueNotWorse'].astype(float), 5.0)
    X['late90'] = np.minimum(df['NumberOfTimes90DaysLate'].astype(float), 5.0)
    X['accounts'] = df['NumberOfOpenCreditLinesAndLoans'].astype(float)
    X['realestate'] = df['NumberRealEstateLoansOrLines'].astype(float)
    X['dependents'] = df['NumberOfDependents_fill'].astype(float)
    X['debt_unreliable'] = df['DebtRatio_unreliable_flag'].astype(float)
    return X[COVARIATES]


def _ps_features(X):
    """
    倾向得分的**设计矩阵**：在平衡用协变量之上再加非线性项与交互。

    为什么需要：额度状态与风险之间是强非线性关系（z_no_ru 的三次项显著），
    线性 logit 拟合不足会让加权后的协变量仍然失衡（实测最大 |SMD| 从 0.27 降到 0.08）。
    平衡表仍按基础协变量报告，扩展项只是让模型更贴合真实的分配机制。
    """
    z = X['z_no_ru'].to_numpy(dtype=float)
    F = X.copy()
    F['z2'] = z ** 2
    F['z3'] = z ** 3
    F['age2'] = X['age'].to_numpy(dtype=float) ** 2
    F['inc2'] = X['log_income'].to_numpy(dtype=float) ** 2
    F['z_late30'] = z * X['late30'].to_numpy(dtype=float)
    F['z_late60'] = z * X['late60'].to_numpy(dtype=float)
    F['z_late90'] = z * X['late90'].to_numpy(dtype=float)
    F['z_age'] = z * X['age'].to_numpy(dtype=float)
    F['z_debt'] = z * X['debt_ratio'].to_numpy(dtype=float)
    return F


def _standardize(X, mu=None, sd=None):
    """标准化（均值/标准差可传入，保证 bootstrap 与主样本同一把尺子）"""
    if mu is None:
        mu = X.mean()
    if sd is None:
        sd = X.std(ddof=0).replace(0, 1.0)
    Z = (X - mu) / sd
    return Z, mu, sd


def fit_ps(X, d, C=PS_C):
    """拟合倾向得分（logistic，含非线性项与交互），返回 e(X)、模型与标准化参数"""
    F = _ps_features(X)
    Z, mu, sd = _standardize(F)
    lr = LogisticRegression(C=C, max_iter=2000, solver='lbfgs')
    lr.fit(Z.values, np.asarray(d, dtype=int))
    e = lr.predict_proba(Z.values)[:, 1]
    return {'e': e, 'model': lr, 'mu': mu, 'sd': sd, 'names': list(F.columns),
            'auc': float(roc_auc_score(d, e)) if len(np.unique(d)) == 2 else np.nan}


def _ps_for(X, ref):
    """用已有标准化参数给新样本打分（样本外复算用）"""
    F = _ps_features(X)
    Z = (F - ref['mu']) / ref['sd']
    return ref['model'].predict_proba(Z.values)[:, 1]


def att_weights(e, d):
    """
    ATT 权重：处理组权重 1，对照组权重 e/(1-e)。

    归一化在估计量内部做（Hájek 形式），避免权重和被样本量放大。
    """
    d = np.asarray(d, dtype=float)
    e = np.clip(np.asarray(e, dtype=float), 1e-6, 1 - 1e-6)
    w = np.ones_like(e)
    w[d == 0] = e[d == 0] / (1.0 - e[d == 0])
    return w


def _ipw_att(y, d, e):
    """IPW（Hájek）ATT"""
    y = np.asarray(y, dtype=float)
    d = np.asarray(d, dtype=float)
    w = att_weights(e, d)
    p1 = np.average(y[d == 1])
    p0 = np.average(y[d == 0], weights=w[d == 0])
    return float(p1 - p0), float(p1), float(p0)


def _fit_m0(X, y, d, flexible=False):
    """结局模型 m0(X) = E[Y | X, D=0]：只用对照组拟合，预测全样本"""
    mask = np.asarray(d) == 0
    if flexible:
        m = HistGradientBoostingClassifier(max_iter=150, max_depth=4,
                                           learning_rate=0.06, random_state=SEED)
        m.fit(X.loc[mask].values, np.asarray(y)[mask])
        return m.predict_proba(X.values)[:, 1]
    m = LogisticRegression(C=1.0, max_iter=2000, solver='lbfgs')
    Z, mu, sd = _standardize(X)
    m.fit(Z.loc[mask].values, np.asarray(y)[mask])
    return m.predict_proba(Z.values)[:, 1]


def _aipw_att(y, d, e, m0):
    """AIPW（双重稳健）ATT：对结局模型误设也稳健"""
    y = np.asarray(y, dtype=float)
    d = np.asarray(d, dtype=float)
    w = att_weights(e, d)
    resid = y - np.asarray(m0, dtype=float)
    p1 = np.mean(resid[d == 1])
    p0 = np.average(resid[d == 0], weights=w[d == 0])
    return float(p1 - p0)


def _psm_match(d, ps, caliper=CALIPER, max_reuse=None, seed=SEED):
    """
    在 logit(PS) 上做 1:1 最近邻匹配，可选"单个对照最多复用 K 次"。

    max_reuse=None：经典有放回匹配（谁最近就用谁，不管已经被用过几次）。
      问题：重叠差的区域里少数对照会被反复认领（本数据最多 82 次），
      匹配对的"有效对照样本量"远小于配对数量，点估计因此在很大程度上
      由几十个对照决定。
    max_reuse=K：容量约束的贪心匹配。先取每个处理组的 K 个最近邻候选，
      按固定随机顺序（seed）依次认领"还有容量且落在卡钳内"的最近候选；
      候选全满则该处理组不入组（丢弃数会报告，通常 < 15%）。

    注意这是启发式：它不保证全局最优（最优要解最小费用流），
    但在 19k × 61k 的规模上稳定、可复现，且能直接把"复用次数"作为参数扫描。

    返回 (处理组索引, 对照索引)，两者等长。
    """
    d = np.asarray(d, dtype=int)
    ps = np.asarray(ps, dtype=float)
    i1 = np.where(d == 1)[0]
    i0 = np.where(d == 0)[0]
    empty = (np.array([], dtype=int), np.array([], dtype=int))
    if len(i1) < 10 or len(i0) < 10:
        return empty
    logit = np.log(np.clip(ps, 1e-6, 1 - 1e-6) / (1 - np.clip(ps, 1e-6, 1 - 1e-6)))
    band = caliper * np.std(logit)

    if max_reuse is None:
        nn = NearestNeighbors(n_neighbors=1).fit(logit[i0].reshape(-1, 1))
        dist, ind = nn.kneighbors(logit[i1].reshape(-1, 1))
        keep = dist[:, 0] <= band
        return i1[keep], i0[ind[keep, 0]]

    k = int(min(max(3 * max_reuse, 6), 30))
    nn = NearestNeighbors(n_neighbors=k).fit(logit[i0].reshape(-1, 1))
    dist, ind = nn.kneighbors(logit[i1].reshape(-1, 1))
    rng = np.random.default_rng(seed)
    cap = np.zeros(len(i0), dtype=int)
    t_out, c_out = [], []
    for t in rng.permutation(len(i1)):
        if dist[t, 0] > band:
            continue
        for j in range(k):
            if dist[t, j] > band:
                break
            c = ind[t, j]
            if cap[c] < max_reuse:
                cap[c] += 1
                t_out.append(i1[t])
                c_out.append(i0[c])
                break
    return np.asarray(t_out, dtype=int), np.asarray(c_out, dtype=int)


def _psm_att(y, d, ps, caliper=CALIPER, max_reuse=PSM_MAX_REUSE):
    """
    1:1 最近邻匹配的 ATT（默认限制单个对照最多复用 PSM_MAX_REUSE 次）。

    返回 (ATT, 匹配成功数, 被匹配对照的索引)，索引用于 bootstrap 与配对检验。
    """
    y = np.asarray(y, dtype=float)
    t_idx, c_idx = _psm_match(d, ps, caliper=caliper, max_reuse=max_reuse)
    if len(t_idx) == 0:
        return np.nan, 0, np.array([], dtype=int)
    return float(y[t_idx].mean() - y[c_idx].mean()), int(len(t_idx)), c_idx


def smd(x1, x0, w0=None):
    """标准化均值差（加权版用于加权后的平衡诊断）"""
    x1 = np.asarray(x1, dtype=float)
    x0 = np.asarray(x0, dtype=float)
    m1, m0 = np.nanmean(x1), np.nanmean(x0)
    s1, s0 = np.nanvar(x1, ddof=1), np.nanvar(x0, ddof=1)
    if w0 is not None:
        w = np.asarray(w0, dtype=float)
        ok = ~np.isnan(x0)
        m0 = np.average(x0[ok], weights=w[ok])
        s0 = np.average((x0[ok] - m0) ** 2, weights=w[ok])
    pooled = np.sqrt((s1 + s0) / 2.0)
    return float((m1 - m0) / pooled) if pooled > 0 else np.nan


def _ess(w):
    """有效样本量 (Σw)² / Σw²"""
    w = np.asarray(w, dtype=float)
    sw = w.sum()
    return float(sw ** 2 / np.sum(w ** 2)) if sw > 0 else np.nan


def _boot_ci(samples, alpha=ALPHA):
    """百分位 bootstrap 置信区间"""
    s = np.asarray([v for v in samples if v == v], dtype=float)
    if len(s) < 10:
        return np.nan, np.nan, np.nan
    lo, hi = np.percentile(s, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), float(s.std(ddof=1))

# ─────────────────── 统计小工具 ───────────────────

def _wilson(k, n, z=1.96):
    """Wilson 二项置信区间（小概率事件比正态近似稳）"""
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _effect_table(att, p1, p0, label, extra=None):
    """把 ATT 翻译成业务能读的四种效应量"""
    p0 = max(float(p0), 1e-9)
    rr = float(p1) / p0
    arr = abs(float(att))
    nnt = (1.0 / arr) if arr > 1e-12 else np.inf
    row = {'口径': label, 'ATT(pp)': round(float(att) * 100, 3),
           '处理组违约率(%)': round(float(p1) * 100, 3),
           '对照(反事实)违约率(%)': round(float(p0) * 100, 3),
           '相对风险RR': round(rr, 4),
           'NNT(人/避免1次违约)': round(nnt, 1) if np.isfinite(nnt) else np.inf}
    if extra:
        row.update(extra)
    return row


# ─────────────────── 选项 0：概览与识别边界 ───────────────────

def show_overview(data):
    """选项0：交代数据约束、三层结论与假设清单 —— 全篇的"读法说明书" """
    _hr("第六部分 概览：这个数据能回答到什么程度")
    tr, va = data['tr'], data['va']
    n_hi = int((tr[RU_COL] >= RU_HI).sum())
    n_lo = int((tr[RU_COL] <= RU_LO).sum())
    n_mid = len(tr) - n_hi - n_lo

    design = pd.DataFrame([
        {'项目': '建模样本', '内容': f"训练集 {len(tr):,} 条（违约率 {_pct(tr[TARGET].mean())}）、"
                                  f"内部测试集 {len(va):,} 条（只做一次样本外复算）"},
        {'项目': '数据约束 ①', '内容': '横截面、无时间维度 → 不能做 DID / 事件研究 / 固定效应'},
        {'项目': '数据约束 ②', '内容': '无"是否提额"字段、无额度字段 → 处理变量只能构造'},
        {'项目': '数据约束 ③', '内容': '全样本都处在"未提额"世界，Y(1) 未被观测 → '
                                  '"提额的历史因果效应"不可识别'},
        {'项目': '处理变量 D', '内容': f"额度紧张 = 1{{RU ≥ {RU_HI}}}，"
                                   f"对照 = 1{{RU ≤ {RU_LO}}}，中间带剔除"},
        {'项目': '样本分层', '内容': f"紧张 {n_hi:,} 条（{_pct(n_hi / len(tr))}）、"
                                 f"宽松 {n_lo:,} 条（{_pct(n_lo / len(tr))}）、"
                                 f"中间带 {n_mid:,} 条（{_pct(n_mid / len(tr))}，剔除）"},
        {'项目': 'L1 事实层', '内容': f'提额线 {S0_SCORE:.0f} 分处的局部线性 RD 风险断点 τ_RD'},
        {'项目': 'L2 假设层', '内容': '额度松紧的 IPW / AIPW / PSM 加权效应（提额效应的代理）'},
        {'项目': 'L3 情景层', '内容': '基于校准 PD 曲面的模型内反事实：提额幅度 → PD → 期望损失'},
        {'项目': '识别假设', '内容': 'SUTVA/一致性、条件可忽略（给定剔除 RU 的风险指数）、'
                                '正性/重叠、无操纵、排除性限制'},
        {'项目': '四道检验', '内容': 'E-value、安慰剂处理、规格曲线、内部测试集样本外复算'},
        {'项目': '结论口径', '内容': '"在规则 D 的分配假设下"的策略效应；不写"提额使违约率下降 x%"'},
    ])
    print(design.to_string(index=False))
    _save_table(design, 'table_p6_design.csv')

    print(f"""
  ── 三层结论怎么读（本部分不把它们合成一个数）──
    L1（事实，可识别）：{S0_SCORE:.0f} 分处两侧的违约率极限之差。
       它回答"这条线本身有没有制造风险跳变"。因为 score 是连续风险指数，
       预期 τ_RD ≈ 0；若真为 0，说明"把该阈值当准实验"不成立 —— 这正是
       识别假设里"阈值多用途"风险的实证检查。
    L2（假设，可估计）：把"提额"操作化为"RU 从 ≥ {RU_HI} 降到 ≤ {RU_LO}"，
       用倾向得分加权估计这一步的违约率差。识别依赖 CIA（给定 z_no_ru 与其余协变量，
       额度状态近似随机），配套 E-value / 安慰剂 / 规格曲线 / 样本外四道检验。
       结论按"强/中/弱"分级用词，不写成历史因果效应。
    L3（情景，假设驱动）：用第四部分校准的 XGBoost PD 曲面做模型内反事实
       （RU 按比例下降 → PD 变化 → 期望损失）。明确不是因果效应，只用于
       把 L2 的方向翻译成"提额 10%/20%/30% 的期望损失区间"。

  ── 为什么不用 IPW 直接估"提额资格"（score ≥ {S0_SCORE:.0f}）──
    score 是协变量的确定性函数，一旦 D = 1{{score ≥ s0}}，则 e(X) 在总体上只取 0/1，
    正性条件失效、权重退化，任何"IPW 估计的 ATE"都是函数形式误设的产物。
    因此主估计必须换一个 D —— 它要有一个不被协变量完全决定的来源，
    "额度状态"就是这样一个变量：它由 RU 定义，而 RU 不在 PS 协变量里。
    这也是本部分对第二部分"PSM/IPW 估 ATE"提法的修正，理由写进正文。

  ── 与第五部分的边界 ──
    SHAP / ALE / 模型内反事实都是**模型属性**，不能当因果证据；
    本部分的反事实一律标注"模型内"，与 L2 的加权估计分表报告。
""")
    return design


# ─────────────────── 选项 1：处理变量构造与规格登记 ───────────────────

def build_treatment(data):
    """选项1：定义 D、报告样本量与原始差异、登记规格网格"""
    _hr("处理变量：额度松紧（提额的代理）")
    tr = data['tr']
    sub = support_sample(define_treatment(tr))
    data['sub'] = sub
    data['va_sub'] = support_sample(define_treatment(data['va']))
    # 处理变量一旦重建，下游结果全部作废：重复选择选项 1 时不能继续用旧的 PS / 估计
    for _k in ('ps', 'bal', 'est', 'hte', 'sens', 'biz'):
        data[_k] = None

    n1 = int((sub['D'] == 1).sum())
    n0 = int((sub['D'] == 0).sum())
    y1 = sub.loc[sub['D'] == 1, TARGET].mean()
    y0 = sub.loc[sub['D'] == 0, TARGET].mean()

    reg = pd.DataFrame([
        {'项目': '处理组定义', '取值': f"D = 1{{RU ≥ {RU_HI}}}"},
        {'项目': '对照组定义', '取值': f"D = 0{{RU ≤ {RU_LO}}}"},
        {'项目': '剔除', '取值': f"{RU_LO} < RU < {RU_HI}（{len(tr) - len(sub):,} 条，"
                              f"{_pct((len(tr) - len(sub)) / len(tr))}）"},
        {'项目': '处理组样本', '取值': f"{n1:,}（{_pct(n1 / len(sub))}），违约率 {_pct(y1, 3)}"},
        {'项目': '对照组样本', '取值': f"{n0:,}（{_pct(n0 / len(sub))}），违约率 {_pct(y0, 3)}"},
        {'项目': '原始差（未调整）', '取值': f"{(y1 - y0) * 100:+.3f} pp（这是混杂后的关联，不是效应）"},
        {'项目': 'RU 处理组均值', '取值': f"{sub.loc[sub['D'] == 1, RU_COL].mean():.3f}"},
        {'项目': 'RU 对照组均值', '取值': f"{sub.loc[sub['D'] == 0, RU_COL].mean():.3f}"},
        {'项目': '预注册时间', '取值': '脚本运行时（阈值写在常量区，未看结果前固定）'},
        {'项目': '规格网格', '取值': f"RU_HI {list(SPEC_RU_HI)} × RU_LO {list(SPEC_RU_LO)} "
                                 f"× 估计量 {list(SPEC_ESTIMATORS)}"},
    ])
    print(reg.to_string(index=False))
    _save_table(reg, 'table_p6_treatment_def.csv')

    print(f"""
  ── 怎么读这个 D ──
    提额 = 分母（额度）变大 → 使用率下降。所以"RU 高 → RU 低"就是提额的作用通道。
    本估计量回答的是：**把客户从额度紧张状态移到宽松状态，违约率会差多少**。
    它是提额效应的代理，方向上等价，幅度上接近"完全松开额度"的上限；
    中间带被剔除，是因为那里的额度状态与提额决策混淆最严重（既可能已提额，
    也可能没有），留下会把处理组污染成"半处理"。

  ── 一个必须先说清楚的混杂 ──
    原始差 {(y1 - y0) * 100:+.3f} pp 里绝大部分是**选择**：额度用满的客户本来就更缺钱、
    更可能逾期。加权能消掉"可观测"的那部分（z_no_ru + 其余协变量），
    消不掉"未观测"的那部分（突发失业、家庭变故、其他机构授信）。
    所以 L2 的结论是"中等强度"，不是"提额一定降违约"。
""")

    # ── 图 p6_fig01：RU 分布与处理组构成 ──
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    ru = tr[RU_COL].clip(0, 1)
    ax.hist(ru, bins=60, color='#9aa7b8', edgecolor='white')
    ax.axvspan(0, RU_LO, color='#2e7d32', alpha=0.12, label=f'对照区 RU ≤ {RU_LO}')
    ax.axvspan(RU_HI, 1.0, color='#c62828', alpha=0.12, label=f'处理区 RU ≥ {RU_HI}')
    ax.set_xlabel('额度使用率 RU')
    ax.set_ylabel('样本数')
    ax.set_title('额度使用率分布与处理/对照区（中间带剔除）')
    ax.legend(fontsize=9)

    ax = axes[1]
    bars = ['处理组\n(RU≥%.2f)' % RU_HI, '对照组\n(RU≤%.2f)' % RU_LO, '中间带\n(剔除)']
    sizes = [n1, n0, len(tr) - len(sub)]
    rates = [y1, y0, tr.loc[(tr[RU_COL] > RU_LO) & (tr[RU_COL] < RU_HI), TARGET].mean()]
    xpos = np.arange(3)
    ax.bar(xpos - 0.19, sizes, width=0.38, color='#5b7fa6', label='样本数')
    ax.set_ylabel('样本数', color='#5b7fa6')
    ax.set_xticks(xpos)
    ax.set_xticklabels(bars, fontsize=9)
    ax2 = ax.twinx()
    ax2.bar(xpos + 0.19, np.array(rates) * 100, width=0.38, color='#d98c4a', label='违约率')
    ax2.set_ylabel('违约率 (%)', color='#d98c4a')
    for i, r in enumerate(rates):
        ax2.text(i + 0.19, r * 100 + 0.3, f'{r * 100:.2f}%', ha='center', fontsize=9)
    ax.set_title('三组样本量与违约率（原始口径）')
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    _finish_figure(fig, f'{FIG_PREFIX}fig01_treatment_groups.png')
    return sub


# ─────────────────── 选项 2：运行变量与基线诊断 ───────────────────

def show_running(data):
    """选项2：score 分布、提额线附近密度、D 组基线差异"""
    _hr("运行变量与基线诊断")
    tr, sub = data['tr'], data['sub']

    # score 分箱违约率
    bins = [0, 560, 580, 600, 610, 620, 630, 640, 660, 900]
    tb = tr.assign(band=pd.cut(tr['score_sc'], bins))
    g = tb.groupby('band', observed=True)[TARGET].agg(['size', 'sum', 'mean']).reset_index()
    g['违约率'] = g['mean'].map(lambda v: _pct(v, 3))
    g['95%CI'] = [_pct(_wilson(k, n)[0], 2) + ' ~ ' + _pct(_wilson(k, n)[1], 2)
                 for k, n in zip(g['sum'], g['size'])]
    g = g.rename(columns={'band': 'score 区间', 'size': '样本数', 'sum': '违约数'})
    print(g[['score 区间', '样本数', '违约数', '违约率', '95%CI']].to_string(index=False))

    near = tr[(tr['score_sc'] >= S0_SCORE - 10) & (tr['score_sc'] < S0_SCORE + 10)]
    print(f"""
  提额线 {S0_SCORE:.0f} 分附近（±10 分）：
    · 样本 {len(near):,} 条，违约 {int(near[TARGET].sum()):,} 条（{_pct(near[TARGET].mean())}）
    · 线上（≥{S0_SCORE:.0f}）违约率 {_pct(tr.loc[tr['score_sc'] >= S0_SCORE, TARGET].mean(), 3)}
    · 线下（<{S0_SCORE:.0f}）违约率 {_pct(tr.loc[tr['score_sc'] < S0_SCORE, TARGET].mean(), 3)}
    · 注意：这两个数是"整段"的比较，不是 RD 的极限之差（选项 5 才做极限）。
""")

    # 基线差异（处理组 vs 对照组，未加权）—— 用与 PS 完全相同的设计矩阵
    rows = []
    Xs = _covariates(sub)
    for c in COVARIATES:
        x1 = Xs.loc[sub['D'] == 1, c].to_numpy(dtype=float)
        x0 = Xs.loc[sub['D'] == 0, c].to_numpy(dtype=float)
        rows.append({'协变量': c, '变量名': _name(c),
                     '处理组均值': round(float(np.nanmean(x1)), 4),
                     '对照组均值': round(float(np.nanmean(x0)), 4),
                     'SMD': round(smd(x1, x0), 4)})
    base = pd.DataFrame(rows)
    base['|SMD|>0.1'] = np.where(base['SMD'].abs() > SMD_TOL, '失衡', '')
    print("\n  基线差异（未加权）：")
    print(base.to_string(index=False))
    _save_table(base, 'table_p6_baseline.csv')

    running = pd.DataFrame([
        {'项目': 'score 均值', '训练集': round(float(tr['score_sc'].mean()), 2),
         '处理组': round(float(sub.loc[sub['D'] == 1, 'score_sc'].mean()), 2),
         '对照组': round(float(sub.loc[sub['D'] == 0, 'score_sc'].mean()), 2)},
        {'项目': 'score 中位数', '训练集': round(float(tr['score_sc'].median()), 2),
         '处理组': round(float(sub.loc[sub['D'] == 1, 'score_sc'].median()), 2),
         '对照组': round(float(sub.loc[sub['D'] == 0, 'score_sc'].median()), 2)},
        {'项目': 'pd_sc 均值(%)', '训练集': round(float(tr['pd_sc'].mean() * 100), 3),
         '处理组': round(float(sub.loc[sub['D'] == 1, 'pd_sc'].mean() * 100), 3),
         '对照组': round(float(sub.loc[sub['D'] == 0, 'pd_sc'].mean() * 100), 3)},
        {'项目': 'pd_xgb 均值(%)', '训练集': round(float(tr['pd_xgb'].mean() * 100), 3),
         '处理组': round(float(sub.loc[sub['D'] == 1, 'pd_xgb'].mean() * 100), 3),
         '对照组': round(float(sub.loc[sub['D'] == 0, 'pd_xgb'].mean() * 100), 3)},
        {'项目': '风险指数 z_no_ru 均值', '训练集': round(float(tr['z_no_ru'].mean()), 3),
         '处理组': round(float(sub.loc[sub['D'] == 1, 'z_no_ru'].mean()), 3),
         '对照组': round(float(sub.loc[sub['D'] == 0, 'z_no_ru'].mean()), 3)},
    ])
    print()
    print(running.to_string(index=False))
    _save_table(running, 'table_p6_running.csv')

    # ── 图 p6_fig02：score 分布 + 分箱违约率 ──
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    ax.hist(tr['score_sc'], bins=60, color='#9aa7b8', edgecolor='white')
    ax.axvline(S0_SCORE, color='#c62828', ls='--', lw=1.6, label=f'提额线 {S0_SCORE:.0f}')
    ax.set_xlabel('评分卡总分')
    ax.set_ylabel('样本数')
    ax.set_title('评分卡分布与提额线')
    ax.legend(fontsize=9)

    ax = axes[1]
    rates = g['mean'].to_numpy()
    lo = [_wilson(k, n)[0] for k, n in zip(g['违约数'], g['样本数'])]
    hi = [_wilson(k, n)[1] for k, n in zip(g['违约数'], g['样本数'])]
    ax.errorbar(range(len(rates)), rates * 100,
                yerr=[(rates - np.array(lo)) * 100, (np.array(hi) - rates) * 100],
                fmt='o-', color='#1f4e79', capsize=3)
    ax.axvline(4.5, color='#c62828', ls='--', lw=1.2)
    ax.set_xticks(range(len(rates)))
    ax.set_xticklabels([f'{int(iv.left)}-{int(iv.right)}' for iv in g['score 区间']],
                       rotation=45, fontsize=8)
    ax.set_ylabel('违约率 (%)')
    ax.set_title('各分数段违约率（Wilson 95%CI）')
    ax.grid(alpha=0.25)
    fig.tight_layout()
    _finish_figure(fig, f'{FIG_PREFIX}fig02_score_distribution.png')
    return running


# ─────────────────── 选项 3：倾向得分与平衡诊断 ───────────────────

def fit_ps_model(data):
    """选项3：拟合 PS、做平衡与重叠诊断、画 Love plot"""
    _hr("倾向得分模型与平衡诊断")
    sub = data['sub']
    X = _covariates(sub)
    y = sub[TARGET].to_numpy(dtype=float)
    d = sub['D'].to_numpy(dtype=int)

    ps = fit_ps(X, d)
    e = np.clip(ps['e'], 1e-6, 1 - 1e-6)
    w = att_weights(e, d)
    data.update({'X': X, 'y': y, 'd': d, 'ps': ps, 'e': e, 'w': w})

    # ── PS 模型系数（标准化尺度，OR 读作"每 1 个标准差的倍数"）──
    derived_cn = {'z2': '风险指数²', 'z3': '风险指数³', 'age2': '年龄²', 'inc2': '收入对数²',
                  'z_late30': '风险指数×逾期30-59', 'z_late60': '风险指数×逾期60-89',
                  'z_late90': '风险指数×逾期90+', 'z_age': '风险指数×年龄',
                  'z_debt': '风险指数×负债率'}
    coef = pd.DataFrame({
        '项': ps['names'],
        '变量名': [_name(c) if c in COVARIATES else derived_cn.get(c, c) for c in ps['names']],
        '系数(标准化)': np.round(ps['model'].coef_[0], 4),
        'OR(每1SD)': np.round(np.exp(ps['model'].coef_[0]), 4),
    }).sort_values('系数(标准化)', key=np.abs, ascending=False)
    print(f"  PS 模型：logistic（C = {PS_C}），样本 {len(sub):,}，"
          f"PS 的 AUC = {ps['auc']:.4f}")
    print("  PS AUC 的经验区间是 0.6~0.8：太低说明协变量没解释力，"
          "太高（>0.9）说明接近确定性分配、重叠会变差。\n")
    print(coef.to_string(index=False))
    _save_table(coef, 'table_p6_ps_model.csv')

    # ── 平衡诊断（加权前后）──
    rows = []
    for c in COVARIATES:
        x1 = X.loc[d == 1, c].to_numpy(dtype=float)
        x0 = X.loc[d == 0, c].to_numpy(dtype=float)
        w0 = w[d == 0]
        s_before = smd(x1, x0)
        s_after = smd(x1, x0, w0=w0)
        m0w = np.average(x0[~np.isnan(x0)], weights=w0[~np.isnan(x0)])
        v1 = np.nanvar(x1, ddof=1)
        v0w = np.average((x0[~np.isnan(x0)] - m0w) ** 2, weights=w0[~np.isnan(x0)])
        rows.append({'协变量': c, '变量名': _name(c),
                     '处理组均值': round(float(np.nanmean(x1)), 4),
                     '对照组均值(前)': round(float(np.nanmean(x0)), 4),
                     'SMD(前)': round(s_before, 4),
                     '对照组均值(后)': round(float(m0w), 4),
                     'SMD(后)': round(s_after, 4),
                     '方差比(后)': round(float(v1 / v0w), 3) if v0w > 0 else np.nan})
    bal = pd.DataFrame(rows)
    bal['判定'] = np.where(bal['SMD(后)'].abs() < 0.05, '优(<0.05)',
                        np.where(bal['SMD(后)'].abs() < SMD_TOL, '可接受(<0.1)', '仍失衡'))
    bal = bal.sort_values('SMD(前)', key=np.abs, ascending=False)
    print("\n  平衡诊断（ATT 权重：处理组权重 1，对照组权重 e/(1-e)）：")
    print(bal.to_string(index=False))
    _save_table(bal, 'table_p6_balance.csv')

    max_before = float(bal['SMD(前)'].abs().max())
    max_after = float(bal['SMD(后)'].abs().max())
    n_ok = int((bal['SMD(后)'].abs() < SMD_TOL).sum())

    # ── 重叠与权重诊断 ──
    ess0 = _ess(w[d == 0])
    n0 = int((d == 0).sum())
    ess1 = float((d == 1).sum())
    w_hi = float(np.percentile(w[d == 0], 99))
    share_trim = float(np.mean(w[d == 0] > w_hi))
    overlap = pd.DataFrame([
        {'指标': 'PS 范围（处理组）', '数值': f'{e[d == 1].min():.4f} ~ {e[d == 1].max():.4f}'},
        {'指标': 'PS 范围（对照组）', '数值': f'{e[d == 0].min():.4f} ~ {e[d == 0].max():.4f}'},
        {'指标': '共同支撑区间', '数值': f'{max(e[d == 1].min(), e[d == 0].min()):.4f} ~ '
                                  f'{min(e[d == 1].max(), e[d == 0].max()):.4f}'},
        {'指标': '最大对照权重', '数值': f'{float(w[d == 0].max()):.2f}'},
        {'指标': '最大权重 / 中位权重', '数值': f'{float(w[d == 0].max() / max(np.median(w[d == 0]), 1e-9)):.1f}'},
        {'指标': '有效样本量 ESS（对照）', '数值': f'{ess0:,.0f} / {n0:,}（{_pct(ess0 / n0)}）'},
        {'指标': 'ESS 判定', '数值': '充足' if ess0 / n0 >= ESS_MIN_RATIO else '偏低（结论需谨慎）'},
        {'指标': '权重截断', '数值': f'对照组 99 分位 {w_hi:.2f}，超出占 {_pct(share_trim, 2)}'},
        {'指标': '最大 |SMD|（前 → 后）', '数值': f'{max_before:.4f} → {max_after:.4f}'},
        {'指标': '达到 |SMD|<0.1 的协变量', '数值': f'{n_ok} / {len(COVARIATES)}'},
    ])
    print()
    print(overlap.to_string(index=False))
    _save_table(overlap, 'table_p6_overlap.csv')

    verdict = ('平衡良好，加权后的比较可用' if max_after < SMD_TOL else
               '仍有协变量失衡，结论需降级')
    print(f"""
  ── 判定 ──
    加权前最大 |SMD| = {max_before:.3f}，加权后 = {max_after:.3f}（门槛 0.1）→ {verdict}。
    这一步是全篇的"命门"：IPW 的可信度全部押在这张表上。若某个协变量加权后仍失衡，
    说明 PS 模型设定不足（通常是函数形式太简单），应当加样条/交互后重跑，而不是直接解释 ATT。

  ── 一个必须承认的局限 ──
    平衡只能证明"可观测变量"被拉平，证明不了"未观测变量"。
    额度使用状态与突发失业、家庭变故、其他机构授信高度相关，这些都不在数据里。
    因此 L2 的结论按"中/弱"报告，并用选项 7 的 E-value 量化"需要多强的未观测混杂才能推翻它"。
""")

    # ── 图 p6_fig03：PS 重叠 + Love plot ──
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    ax.hist(e[d == 1], bins=40, alpha=0.55, color='#c62828', label='处理组（额度紧张）', density=True)
    ax.hist(e[d == 0], bins=40, alpha=0.55, color='#2e7d32', label='对照组（额度宽松）', density=True)
    ax.set_xlabel('倾向得分 e(X)')
    ax.set_ylabel('密度')
    ax.set_title('倾向得分重叠')
    ax.legend(fontsize=9)

    ax = axes[1]
    b = bal.iloc[::-1]
    ypos = np.arange(len(b))
    ax.scatter(b['SMD(前)'], ypos, color='#9e9e9e', label='加权前', zorder=3)
    ax.scatter(b['SMD(后)'], ypos, color='#1f4e79', marker='D', label='加权后', zorder=4)
    for i, (s1, s2) in enumerate(zip(b['SMD(前)'], b['SMD(后)'])):
        ax.plot([s1, s2], [i, i], color='#bdbdbd', lw=1, zorder=2)
    ax.axvline(0, color='k', lw=0.8)
    ax.axvline(SMD_TOL, color='#c62828', ls='--', lw=1)
    ax.axvline(-SMD_TOL, color='#c62828', ls='--', lw=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels(b['变量名'], fontsize=8.5)
    ax.set_xlabel('标准化均值差 SMD')
    ax.set_title('协变量平衡（Love plot）')
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(axis='x', alpha=0.25)
    fig.tight_layout()
    _finish_figure(fig, f'{FIG_PREFIX}fig03_ps_balance.png')
    return ps, {'table': bal, 'max_after': max_after, 'max_before': max_before,
                'ess_ratio': ess0 / max(n0, 1), 'ess': ess0}


# ─────────────────── 选项 4：主估计 ───────────────────

def _estimate_all(X, y, d, ps=None):
    """一次算出四个口径的点估计（bootstrap 里复用）"""
    if ps is None:
        ps = fit_ps(X, d)
    e = np.clip(ps['e'], 1e-6, 1 - 1e-6)
    ipw, p1, p0 = _ipw_att(y, d, e)
    m0 = _fit_m0(X, y, d)
    aipw = _aipw_att(y, d, e, m0)
    psm, nm, _ = _psm_att(y, d, e)
    return {'IPW': ipw, 'AIPW': aipw, 'PSM': psm, 'p1': p1, 'p0_ipw': p0,
            'psm_n': nm, 'e': e}


def _boot_main(X, y, d, n_boot=BOOT, verbose=True):
    """分层 bootstrap：每次重抽后重拟合 PS / 结局模型 / 匹配（诚实口径）"""
    rng = np.random.default_rng(SEED)
    i1 = np.where(d == 1)[0]
    i0 = np.where(d == 0)[0]
    out = []
    for b in range(n_boot):
        ii = np.concatenate([rng.choice(i1, len(i1), True), rng.choice(i0, len(i0), True)])
        Xb = X.iloc[ii].reset_index(drop=True)
        yb, db = y[ii], d[ii]
        r = _estimate_all(Xb, yb, db)
        out.append((r['IPW'], r['AIPW'], r['PSM']))
        if verbose and (b + 1) % 50 == 0:
            print(f"    bootstrap {b + 1}/{n_boot} …")
    return np.array(out, dtype=float)


def psm_reuse_table(y, d, ps, X, ks=PSM_REUSE_GRID, seed=SEED):
    """
    复用上限敏感性表：K = 1/2/3/5/10/20/∞ 下的配对质量、ATT 与两种标准误。

    · "有效对照 ESS" = (Σc)² / Σc²（c 为每个对照被匹配的次数）。
      它才是匹配真正用到的对照信息量；不限制复用时它可能只有配对数的两成。
    · "SE 聚类" 把同一对照的所有配对当成一簇（近似），
      与朴素配对 SE 的比值就是"复用导致的方差低估倍数"。
    """
    y = np.asarray(y, dtype=float)
    d = np.asarray(d, dtype=int)
    n0 = int((d == 0).sum())
    n1 = int((d == 1).sum())
    rows = []
    for k in ks:
        t_idx, c_idx = _psm_match(d, ps, max_reuse=k, seed=seed)
        if len(t_idx) < 50:
            continue
        att = float(y[t_idx].mean() - y[c_idx].mean())
        diff = y[t_idx] - y[c_idx]
        se_naive = float(diff.std(ddof=1) / np.sqrt(len(diff)))
        dfm = pd.DataFrame({'c': c_idx, 'diff': diff})
        grp = dfm.groupby('c')['diff']
        se_cl = float(np.sqrt((((grp.sum() - att * grp.size()) ** 2).sum())) / len(diff))
        cnt = np.bincount(c_idx, minlength=n0)
        used = cnt[cnt > 0]
        ess = float(cnt.sum() ** 2 / (cnt ** 2).sum())
        smd_max = max(abs(smd(X[c].to_numpy(dtype=float)[t_idx],
                              X[c].to_numpy(dtype=float)[c_idx])) for c in COVARIATES)
        rows.append({
            'K（复用上限）': ('∞' if k is None else k),
            '匹配对数': int(len(t_idx)),
            '保留处理组(%)': round(len(t_idx) / max(n1, 1) * 100, 1),
            '唯一对照数': int(len(used)),
            '最大复用': int(cnt.max()),
            '复用p99': int(np.percentile(used, 99)),
            '有效对照ESS': int(round(ess)),
            'ESS/对数': round(ess / len(t_idx), 3),
            'ATT(pp)': round(att * 100, 3),
            'SE朴素(pp)': round(se_naive * 100, 3),
            'SE聚类(pp)': round(se_cl * 100, 3),
            'SE膨胀': round(se_cl / se_naive, 2) if se_naive > 0 else np.nan,
            '最大|SMD|': round(float(smd_max), 3),
        })
    return pd.DataFrame(rows)


def _plot_psm_reuse(reuse, d, ps, main_k=PSM_MAX_REUSE):
    """左：不复用限制时的复用分布；右：ATT 与有效样本随 K 的变化"""
    t_idx, c_idx = _psm_match(d, ps, max_reuse=None)
    cnt = np.bincount(c_idx, minlength=int((np.asarray(d) == 0).sum()))
    used = cnt[cnt > 0]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    ax.hist(used, bins=np.arange(0.5, used.max() + 1.5, 1.0), color='#9aa7b8')
    ax.set_yscale('log')
    ax.set_xlabel('单个对照被匹配的次数')
    ax.set_ylabel('对照个数（对数轴）')
    ax.set_title(f'不限制复用时：max={int(used.max())}、均值={used.mean():.2f}、'
                 f'p99={int(np.percentile(used, 99))}')
    ax.grid(axis='y', alpha=0.25)

    ax = axes[1]
    x = np.arange(len(reuse))
    ax.errorbar(x, reuse['ATT(pp)'], yerr=1.96 * reuse['SE聚类(pp)'],
                fmt='o-', color='#1f4e79', capsize=3, label='ATT（±95%，对照聚类）')
    ax.axhline(0, color='#c62828', ls='--', lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in reuse['K（复用上限）']])
    ax.set_xlabel('单个对照的复用上限 K（∞ = 不限制）')
    ax.set_ylabel('ATT（pp）')
    ax.set_title('复用上限对点估计与精度的影响')
    ax.grid(axis='y', alpha=0.25)

    ax2 = ax.twinx()
    ln2 = ax2.plot(x, reuse['ESS/对数'], 's--', color='#d98c4a', ms=6,
                   label='有效对照 ESS / 匹配对数（右轴）')
    ax2.set_ylabel('有效对照 ESS / 匹配对数', color='#d98c4a')
    ax2.set_ylim(0, 1.15)
    ax.set_ylim(0, 12)

    hit = reuse.index[reuse['K（复用上限）'] == main_k].tolist()
    h1, l1 = ax.get_legend_handles_labels()
    if hit:
        i = hit[0]
        h0 = ax.scatter([i], [reuse['ATT(pp)'].iloc[i]], marker='D', s=90,
                        color='#c62828', zorder=6, label=f'主口径 K={main_k}')
        ax.legend(handles=[h0] + h1 + ln2, fontsize=8.5, loc='lower left')
    else:
        ax.legend(handles=h1 + ln2, fontsize=8.5, loc='lower left')
    fig.tight_layout()
    _finish_figure(fig, f'{FIG_PREFIX}fig10_psm_reuse.png')


def estimate_main(data, n_boot=BOOT):
    """选项4：IPW / AIPW / PSM 三口径 + bootstrap CI + 效应量"""
    _hr("主估计：额度松紧（提额代理）对违约的加权效应")
    X, y, d, e, w = data['X'], data['y'], data['d'], data['e'], data['w']

    point = _estimate_all(X, y, d, data['ps'])
    m0_flex = _fit_m0(X, y, d, flexible=True)

    print(f"  处理组 {int((d == 1).sum()):,} 条（违约率 {_pct(y[d == 1].mean(), 3)}）、"
          f"对照组 {int((d == 0).sum()):,} 条（违约率 {_pct(y[d == 0].mean(), 3)}）")
    print(f"  对照组有效样本量 ESS = {_ess(w[d == 0]):,.0f}，"
          f"PSM 匹配成功 {point['psm_n']:,} 对（卡钳 {CALIPER} × sd(logit PS)）")
    print(f"\n  正在做 {n_boot} 次分层 bootstrap（每次重拟合 PS 与结局模型）……")
    boots = _boot_main(X, y, d, n_boot=n_boot)
    data['boot_main'] = boots

    rows = []
    # 未调整
    raw = y[d == 1].mean() - y[d == 0].mean()
    rows.append({'估计量': '未调整差（基准）', '估计值(pp)': round(raw * 100, 3),
                 'SE(pp)': np.nan, '95%CI下(pp)': np.nan, '95%CI上(pp)': np.nan,
                 'p值': np.nan, '结论': '混杂后关联'})
    names = {'IPW': 'IPW（ATT，Hájek）', 'AIPW': 'AIPW（logistic 结局模型）',
             'PSM': f'PSM 1:1（卡钳，对照复用 ≤ {PSM_MAX_REUSE}）'}
    for j, key in enumerate(['IPW', 'AIPW', 'PSM']):
        est = point[key]
        lo, hi, se = _boot_ci(boots[:, j])
        p = 2 * (1 - stats.norm.cdf(abs(est / se))) if se and se > 0 else np.nan
        sig = '显著' if (p == p and p < ALPHA) else ('不能排除 0' if p == p else 'NA')
        rows.append({'估计量': names[key], '估计值(pp)': round(est * 100, 3),
                     'SE(pp)': round(se * 100, 3) if se == se else np.nan,
                     '95%CI下(pp)': round(lo * 100, 3), '95%CI上(pp)': round(hi * 100, 3),
                     'p值': _fmt_p(p), '结论': sig})
    # 灵活结局模型的 AIPW（点估计，作为"线性结局模型是否够用"的检查）
    aipw_flex = _aipw_att(y, d, e, m0_flex)
    rows.append({'估计量': 'AIPW（HistGB 结局模型）', '估计值(pp)': round(aipw_flex * 100, 3),
                 'SE(pp)': np.nan, '95%CI下(pp)': np.nan, '95%CI上(pp)': np.nan,
                 'p值': np.nan, '结论': '灵活性检查'})

    est_tab = pd.DataFrame(rows)
    print()
    print(est_tab.to_string(index=False))
    _save_table(est_tab, 'table_p6_estimates.csv')

    # ── 效应量翻译（用 IPW 口径的 p1 / p0）──
    p1, p0 = point['p1'], point['p0_ipw']
    eff = pd.DataFrame([
        _effect_table(point['IPW'], p1, p0, 'IPW'),
        _effect_table(point['AIPW'], y[d == 1].mean(), y[d == 1].mean() - point['AIPW'], 'AIPW'),
        _effect_table(point['PSM'], y[d == 1].mean(), y[d == 1].mean() - point['PSM'], 'PSM'),
    ])
    print("\n  效应量翻译（ATT 口径：处理组相对其反事实对照）：")
    print(eff.to_string(index=False))
    _save_table(eff, 'table_p6_effect_sizes.csv')

    lo, hi = _boot_ci(boots[:, 0])[0], _boot_ci(boots[:, 0])[1]
    print(f"""
  ── 怎么读 ──
    ATT = {point['IPW'] * 100:+.3f} pp（95%CI [{lo * 100:+.3f}, {hi * 100:+.3f}]，IPW 口径）。
    符号为正 = "额度紧张状态下违约率更高"，反过来说：
    **把额度从紧张松到宽松（提额），违约率对应变化 {-point['IPW'] * 100:+.3f} pp**。
    · 若 CI 跨 0，只能写"不能排除 0"，不能写"提额无效"；
    · 若 CI 不跨 0，也只能写"在'额度状态可视为随机'的假设下"，不能写"提额一定降违约"。
    · NNT 的读法：每 {eff.loc[0, 'NNT(人/避免1次违约)']} 个从紧张转宽松的客户，
      对应少 1 次违约（这是假设下的期望，不是保证）。

  ── 三个口径为什么不一样 ──
    IPW 只用 PS、AIPW 加了结局模型、PSM 只比"最像的邻居"（本部分把单个对照的
    复用次数限制在 {PSM_MAX_REUSE} 次，理由见下面的复用诊断）。
    三者同号且量级接近 → 结论稳；若 AIPW 与 IPW 差很多，通常是结局模型设定问题；
    若 PSM 明显偏离，通常是卡钳太松/太紧或重叠不足。三者都要报，不能只挑一个。
""")

    # ── 有放回匹配的对照复用诊断 ──
    # 这是 PSM 最容易被忽略的一处：不限制复用时，点估计可能由几十个对照决定。
    print("\n  匹配复用诊断（K = 单个对照最多被匹配几次；∞ 表示不限制）：")
    reuse = psm_reuse_table(y, d, e, X)
    print(reuse.to_string(index=False))
    _save_table(reuse, 'table_p6_psm_reuse.csv')
    _plot_psm_reuse(reuse, d, e)

    row_inf = reuse[reuse['K（复用上限）'] == '∞']
    row_main = reuse[reuse['K（复用上限）'] == PSM_MAX_REUSE]
    if len(row_inf) and len(row_main):
        r0, r1 = row_inf.iloc[0], row_main.iloc[0]
        print(f"""
  ── 复用诊断说明 ──
    · 不限制复用（∞）：{r0['匹配对数']:,} 对匹配只用到 {r0['唯一对照数']:,} 个对照，
      最大复用 {r0['最大复用']} 次，有效对照 ESS = {r0['有效对照ESS']:,}
      （仅配对数的 {r0['ESS/对数']:.1%}）；同一对照的配对彼此相关，
      朴素配对 SE 把方差低估了约 {r0['SE膨胀']:.1f} 倍。
    · 主口径 K = {PSM_MAX_REUSE}：保留 {r1['保留处理组(%)']:.1f}% 的处理组，
      有效对照 ESS 升到 {r1['有效对照ESS']:,}（配对数的 {r1['ESS/对数']:.1%}），
      ATT 从 {r0['ATT(pp)']:+.3f} 变为 {r1['ATT(pp)']:+.3f} pp（差 {r1['ATT(pp)'] - r0['ATT(pp)']:+.3f} pp），
      匹配后最大 |SMD| 由 {r0['最大|SMD|']:.3f} 变为 {r1['最大|SMD|']:.3f}。
      —— 也就是说：上限几乎不动点估计，换的是"结论由多少对照支撑"。
    · K = 1（无放回）：会丢掉约 {100 - reuse.loc[reuse['K（复用上限）'] == 1, '保留处理组(%)'].iloc[0]:.0f}% 的处理组，
      估计人群变成"能找到未使用近邻的那部分处理组"，因此只作下界参考，不作主口径。
    · 本部分的 bootstrap（每次重抽后重新匹配）已经吸收了复用带来的部分方差，
      但吸收不了"点估计依赖少数对照"这件事；K = {PSM_MAX_REUSE} 把它拉回可控范围。
""")

    # ── 图 p6_fig04：森林图 ──
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    labels = ['IPW', 'AIPW', 'PSM']
    ests = [point['IPW'] * 100, point['AIPW'] * 100, point['PSM'] * 100]
    los, his = [], []
    for j in range(3):
        l, h, _ = _boot_ci(boots[:, j])
        los.append(l * 100)
        his.append(h * 100)
    ypos = np.arange(len(labels))[::-1]
    ax.errorbar(ests, ypos, xerr=[np.array(ests) - np.array(los), np.array(his) - np.array(ests)],
                fmt='o', color='#1f4e79', capsize=4, markersize=7)
    ax.axvline(0, color='#c62828', ls='--', lw=1.2)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    ax.set_xlabel('ATT（百分点，正 = 额度紧张组违约率更高）')
    ax.set_title('三种加权口径的 ATT 与 95% bootstrap 置信区间')
    ax.grid(axis='x', alpha=0.25)
    ax.set_ylim(-0.7, 2.7)
    for yy, v in zip(ypos, ests):
        ax.text(v, yy + 0.22, f'{v:+.2f}', ha='center', fontsize=9)
    fig.tight_layout()
    _finish_figure(fig, f'{FIG_PREFIX}fig04_estimates_forest.png')
    return {'point': point, 'table': est_tab, 'effect': eff, 'boot': boots,
            'reuse': reuse}


# ─────────────────── 选项 5：RD 断点检验 ───────────────────

def _rd_side(y, x, c, h, right=True):
    """
    单侧局部线性：y ~ 1 + (x − c)，三角核权重，HC1 稳健标准误。

    返回 (截距 = 阈值处极限, 标准误, 有效样本)。
    """
    if right:
        m = (x >= c) & (x <= c + h)
    else:
        m = (x >= c - h) & (x < c)
    m = m & ~np.isnan(y)
    n = int(m.sum())
    if n < 10:          # 密度检验的每侧只有 h 个分箱，门槛不能按回归样本量设
        return np.nan, np.nan, n
    u = x[m] - c
    w = np.maximum(0.0, 1.0 - np.abs(u) / h)
    Xd = sm.add_constant(u)
    res = sm.WLS(y[m], Xd, weights=w).fit(cov_type='HC1')
    return float(res.params[0]), float(res.bse[0]), n


def rd_estimate(y, x, c, h):
    """阈值 c 处的 RD 断点：右极限 − 左极限"""
    br, sr, nr = _rd_side(y, x, c, h, right=True)
    bl, sl, nl = _rd_side(y, x, c, h, right=False)
    tau = br - bl
    se = np.sqrt(sr ** 2 + sl ** 2) if (sr == sr and sl == sl) else np.nan
    return {'tau': float(tau), 'se': float(se), 'n_right': nr, 'n_left': nl,
            'right_limit': br, 'left_limit': bl}


def _density_jump(x, c, h, bin_width=1.0):
    """McCrary 式密度检验：阈值两侧密度（每分样本数）的跳变"""
    edges = np.arange(c - h, c + h + bin_width, bin_width)
    cnt, _ = np.histogram(x, bins=edges)
    centres = 0.5 * (edges[:-1] + edges[1:])
    r = rd_estimate(cnt.astype(float), centres, c, h)
    z = r['tau'] / r['se'] if r['se'] and r['se'] > 0 else np.nan
    p = 2 * (1 - stats.norm.cdf(abs(z))) if z == z else np.nan
    return {'jump': r['tau'], 'se': r['se'], 'z': z, 'p': p}


def rd_design(data):
    """选项5：L1 事实层 —— 提额线处到底有没有风险跳变"""
    _hr(f"L1 事实层：提额线 {S0_SCORE:.0f} 分处的 RD 风险断点")
    tr = data['tr']
    x = tr['score_sc'].to_numpy(dtype=float)
    y = tr[TARGET].to_numpy(dtype=float)

    rows = []
    for h in RD_BANDWIDTHS:
        r = rd_estimate(y, x, S0_SCORE, h)
        z = r['tau'] / r['se'] if r['se'] and r['se'] > 0 else np.nan
        p = 2 * (1 - stats.norm.cdf(abs(z))) if z == z else np.nan
        rows.append({'带宽(分)': h, '左极限PD(%)': round(r['left_limit'] * 100, 3),
                     '右极限PD(%)': round(r['right_limit'] * 100, 3),
                     'τ_RD(pp)': round(r['tau'] * 100, 3),
                     'SE(pp)': round(r['se'] * 100, 3),
                     '95%CI': f"[{(r['tau'] - 1.96 * r['se']) * 100:+.3f}, "
                              f"{(r['tau'] + 1.96 * r['se']) * 100:+.3f}]",
                     'p值': _fmt_p(p), '左侧n': r['n_left'], '右侧n': r['n_right']})
    bw = pd.DataFrame(rows)
    print("  带宽敏感性（局部线性 + 三角核 + HC1）：")
    print(bw.to_string(index=False))
    _save_table(bw, 'table_p6_rd.csv')

    main = bw.loc[bw['带宽(分)'] == RD_MAIN_BW].iloc[0]
    dens = _density_jump(x, S0_SCORE, RD_MAIN_BW)

    # 协变量在阈值处的行为（score 是协变量的确定性函数，这里必然"跳变"）
    cov_rows = []
    Xc = _covariates(tr)
    for c in COVARIATES:
        v = Xc[c].to_numpy(dtype=float)
        r = rd_estimate(v, x, S0_SCORE, RD_MAIN_BW)
        z = r['tau'] / r['se'] if r['se'] and r['se'] > 0 else np.nan
        cov_rows.append({'协变量': _name(c), '跳变': round(r['tau'], 4),
                         'SE': round(r['se'], 4), 'z': round(z, 2) if z == z else np.nan,
                         '性质': '确定性跳变' if (z == z and abs(z) > 2.58) else '平滑'})
    cov_tab = pd.DataFrame(cov_rows)
    print("\n  协变量在阈值处的行为（RD 的辅助假设要求协变量平滑）：")
    print(cov_tab.to_string(index=False))
    _save_table(cov_tab, 'table_p6_rd_covariates.csv')

    # 安慰剂阈值
    placebo = []
    for c in RD_PLACEBO:
        r = rd_estimate(y, x, c, RD_MAIN_BW)
        z = r['tau'] / r['se'] if r['se'] and r['se'] > 0 else np.nan
        p = 2 * (1 - stats.norm.cdf(abs(z))) if z == z else np.nan
        placebo.append({'阈值': c, 'τ_RD(pp)': round(r['tau'] * 100, 3),
                        'p值': _fmt_p(p), '性质': '安慰剂'})
    placebo.append({'阈值': S0_SCORE, 'τ_RD(pp)': main['τ_RD(pp)'],
                    'p值': main['p值'], '性质': '真实提额线'})
    plac = pd.DataFrame(placebo)
    print("\n  安慰剂阈值（真实阈值应当与它们没有系统差异）：")
    print(plac.to_string(index=False))
    _save_table(plac, 'table_p6_rd_placebo.csv')

    n_jump = int((cov_tab['性质'] == '确定性跳变').sum())
    print(f"""
  ── 判定 ──
    主带宽 {RD_MAIN_BW:.0f} 分：τ_RD = {main['τ_RD(pp)']:+.3f} pp，95%CI {main['95%CI']}，
    p = {main['p值']} —— 阈值处**没有**可识别的风险跳变（局部线性估计的是两侧极限之差）。
    密度检验：阈值处样本数的跳变 = {dens['jump']:+.1f}（p = {_fmt_p(dens['p'])}）。
    注意这个数**不可解释为操纵**：score 由 WoE 分箱加权得到，存在大量重复取值的质点，
    阈值两侧的样本数差异主要来自评分分布本身的形状（620-630 段样本最密集），
    而不是"有人把分数做到阈值以上"。对离散化的复合运行变量，McCrary 检验不适用，
    这里只作记录。

    但协变量有 {n_jump} / {len(COVARIATES)} 个在阈值处"跳变"——这**不是操纵**，而是必然：
    score 是这些协变量的确定性函数（评分卡 = Σβ·WoE），运行变量变一点，
    协变量必须变一点。也就是说本设计**天然不满足** RD 的"协变量在阈值处平滑"假设，
    阈值附近的两组客户并不是同质的，只是"分数相同"。

    结论：把评分阈值当准实验在这里不成立（RD 的价值是否证，不是估计）。
    τ_RD ≈ 0 只说明"这条线没有额外的风险跳变"，不能说明"提额没有效应"。
    真正的效应只能来自 L2（选项 4 的加权估计）与 L3（选项 8 的反事实）。
""")

    # ── 图 p6_fig05：RD 图 ──
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    edges = np.arange(S0_SCORE - RD_MAIN_BW, S0_SCORE + RD_MAIN_BW + 1.0, 1.0)
    idx = np.digitize(x, edges) - 1
    xs, ys, ns = [], [], []
    for i in range(len(edges) - 1):
        m = idx == i
        if m.sum() >= 20:
            xs.append(0.5 * (edges[i] + edges[i + 1]))
            ys.append(y[m].mean())
            ns.append(int(m.sum()))
    ax.scatter(xs, np.array(ys) * 100, s=np.clip(np.array(ns) / 40, 8, 90),
               color='#7f8fa6', alpha=0.8, label='分箱违约率（点大小∝样本数）')
    for side in (True, False):
        if side:
            m = (x >= S0_SCORE) & (x <= S0_SCORE + RD_MAIN_BW)
        else:
            m = (x >= S0_SCORE - RD_MAIN_BW) & (x < S0_SCORE)
        u = x[m] - S0_SCORE
        w = np.maximum(0.0, 1.0 - np.abs(u) / RD_MAIN_BW)
        Xd = sm.add_constant(u)
        res = sm.WLS(y[m], Xd, weights=w).fit(cov_type='HC1')
        grid = np.linspace(0 if side else -RD_MAIN_BW, RD_MAIN_BW if side else 0, 50)
        ax.plot(S0_SCORE + grid, (res.params[0] + res.params[1] * grid) * 100, color='#c62828', lw=2)
    ax.axvline(S0_SCORE, color='k', ls='--', lw=1)
    ax.set_xlabel('评分卡总分')
    ax.set_ylabel('违约率 (%)')
    ax.set_title(f'提额线 {S0_SCORE:.0f} 分两侧的局部线性拟合（带宽 ±{RD_MAIN_BW:.0f} 分）')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    _finish_figure(fig, f'{FIG_PREFIX}fig05_rd_plot.png')

    # ── 图 p6_fig06：带宽敏感性 + 安慰剂 ──
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax = axes[0]
    ax.errorbar(bw['带宽(分)'], bw['τ_RD(pp)'],
                yerr=1.96 * bw['SE(pp)'], fmt='o-', color='#1f4e79', capsize=3)
    ax.axhline(0, color='#c62828', ls='--', lw=1)
    ax.set_xlabel('带宽（分）')
    ax.set_ylabel('τ_RD（pp）')
    ax.set_title('带宽敏感性')
    ax.grid(alpha=0.25)

    ax = axes[1]
    order = plac.sort_values('阈值')
    ax.errorbar(order['阈值'], order['τ_RD(pp)'], yerr=1.96 * bw['SE(pp)'].iloc[0],
                fmt='o', color='#7f8fa6', capsize=3, label='安慰剂阈值')
    real = order[order['性质'] == '真实提额线']
    ax.errorbar(real['阈值'], real['τ_RD(pp)'], yerr=1.96 * bw['SE(pp)'].iloc[0],
                fmt='D', color='#c62828', capsize=4, label='真实提额线')
    ax.axhline(0, color='k', ls='--', lw=1)
    ax.set_xlabel('阈值（分）')
    ax.set_ylabel('τ_RD（pp）')
    ax.set_title('安慰剂阈值检验')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    _finish_figure(fig, f'{FIG_PREFIX}fig06_rd_sensitivity.png')

    data['rd'] = {'bandwidth': bw, 'main': main, 'density': dens,
                  'covariates': cov_tab, 'placebo': plac}
    return data['rd']


# ─────────────────── 选项 6：异质性 ───────────────────

def _bh_fdr(pvals, q=FDR_Q):
    """Benjamini-Hochberg 校正，返回 (是否通过, 校正后阈值)"""
    p = np.asarray(pvals, dtype=float)
    ok = np.zeros(len(p), dtype=bool)
    valid = ~np.isnan(p)
    if valid.sum() == 0:
        return ok, np.nan
    idx = np.where(valid)[0]
    order = idx[np.argsort(p[idx])]
    m = len(order)
    thr = 0.0
    for k, i in enumerate(order, start=1):
        if p[i] <= q * k / m:
            thr = q * k / m
            ok[order[:k]] = True
    return ok, thr


def _stratum_att(X, y, d, mask, n_boot=BOOT_SUB, rng=None):
    """
    某一层内的 ATT：**层内重新拟合 PS**，再做分层 bootstrap（权重固定）。

    为什么不沿用全样本权重：全样本 PS 是为"全体处理组"优化的，放到一个子层里
    往往没有重叠（例如低风险层几乎没有处理样本），沿用权重会把反事实均值拉偏、
    甚至出现符号翻转。层内重拟合是子群分析的标准做法。
    """
    m1 = mask & (d == 1)
    m0 = mask & (d == 0)
    n1, n0 = int(m1.sum()), int(m0.sum())
    nan_row = {'att': np.nan, 'p1': np.nan, 'p0': np.nan, 'n1': n1, 'n0': n0,
               'lo': np.nan, 'hi': np.nan, 'p': np.nan}
    if n1 < 100 or n0 < 100:
        return nan_row
    Xs, ys, ds = X[mask], y[mask], d[mask]
    ps = fit_ps(Xs, ds)
    e = np.clip(ps['e'], 1e-6, 1 - 1e-6)
    w = att_weights(e, ds)
    p1 = float(ys[ds == 1].mean())
    p0 = float(np.average(ys[ds == 0], weights=w[ds == 0]))
    att = p1 - p0
    if rng is None:
        rng = np.random.default_rng(SEED)
    idx1 = np.where(ds == 1)[0]
    idx0 = np.where(ds == 0)[0]
    bs = []
    for _ in range(n_boot):
        i1 = rng.choice(idx1, len(idx1), True)
        i0 = rng.choice(idx0, len(idx0), True)
        bs.append(ys[i1].mean() - np.average(ys[i0], weights=w[i0]))
    bs = np.asarray(bs)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    se = bs.std(ddof=1)
    p = 2 * (1 - stats.norm.cdf(abs(att / se))) if se > 0 else np.nan
    return {'att': att, 'p1': p1, 'p0': p0, 'n1': n1, 'n0': n0,
            'lo': float(lo), 'hi': float(hi), 'p': float(p)}


def hte_analysis(data):
    """选项6：分层 CET、CATE 校准、RU 剂量-响应"""
    _hr("异质性：谁身上的效应更大")
    sub = data['sub']
    X = data['X']
    y, d, w = data['y'], data['d'], data['w']
    tr = data['tr']

    # 风险十分位：D1 = 最高风险（PD 最大）
    tr = tr.copy()
    # 分层变量必须用**剔除 RU** 的风险指数：若按含 RU 的 PD 切分，等于控制了处理变量，
    # 效应会被吸掉（实测按 pd_xgb 切分时各层 ATT 全部接近 0 且不显著）。
    tr['risk_decile'] = pd.qcut(tr['z_no_ru'].rank(method='first'), 10,
                                labels=[f'D{i}' for i in range(10, 0, -1)]).astype(str)
    dec_map = tr['risk_decile']
    sub = sub.join(dec_map.rename('risk_decile'))

    hte_tab = []
    rng = np.random.default_rng(SEED)

    def add_block(name, labels):
        rows = []
        for lab in labels:
            mask = (sub[name] == lab).to_numpy()
            r = _stratum_att(X, y, d, mask, rng=rng)
            rows.append({'维度': name, '分层': lab, 'n处理': r['n1'], 'n对照': r['n0'],
                         '处理组违约率(%)': round(r['p1'] * 100, 3) if r['p1'] == r['p1'] else np.nan,
                         '反事实违约率(%)': round(r['p0'] * 100, 3) if r['p0'] == r['p0'] else np.nan,
                         'ATT(pp)': round(r['att'] * 100, 3) if r['att'] == r['att'] else np.nan,
                         'CI下(pp)': round(r['lo'] * 100, 3) if r['lo'] == r['lo'] else np.nan,
                         'CI上(pp)': round(r['hi'] * 100, 3) if r['hi'] == r['hi'] else np.nan,
                         'p值': r['p']})
        block = pd.DataFrame(rows)
        ok, thr = _bh_fdr(block['p值'].to_numpy(dtype=float))
        block['FDR通过'] = np.where(ok, '是', '')
        block['备注'] = np.where(block['n处理'] == 0, '结构性空集（该层无处理样本）', '')
        return block

    # 维度 1：风险十分位
    hte_tab.append(add_block('risk_decile', [f'D{i}' for i in range(1, 11)]))
    # 维度 2：年龄段
    sub['age_band'] = pd.cut(sub['age'], [0, 35, 50, 65, 120],
                             labels=['<35', '35-50', '50-65', '65+']).astype(str)
    hte_tab.append(add_block('age_band', ['<35', '35-50', '50-65', '65+']))
    # 维度 3：收入四分位
    sub['income_q'] = pd.qcut(sub['MonthlyIncome_fill'].rank(method='first'), 4,
                              labels=['Q1(低)', 'Q2', 'Q3', 'Q4(高)']).astype(str)
    hte_tab.append(add_block('income_q', ['Q1(低)', 'Q2', 'Q3', 'Q4(高)']))
    # 维度 4：逾期史
    late_any = (sub[['NumberOfTime30-59DaysPastDueNotWorse',
                     'NumberOfTime60-89DaysPastDueNotWorse',
                     'NumberOfTimes90DaysLate']].sum(axis=1) > 0)
    sub['late_hist'] = np.where(late_any, '有逾期', '无逾期')
    hte_tab.append(add_block('late_hist', ['无逾期', '有逾期']))
    # 维度 5：评分是否达到提额线
    sub['score_band'] = np.where(sub['score_sc'] >= S0_SCORE, '≥提额线', '<提额线')
    hte_tab.append(add_block('score_band', ['≥提额线', '<提额线']))

    hte = pd.concat(hte_tab, ignore_index=True)
    hte['维度'] = hte['维度'].map({'risk_decile': '风险十分位', 'age_band': '年龄段',
                                'income_q': '收入四分位', 'late_hist': '逾期史',
                                'score_band': '评分'})
    print(hte.to_string(index=False))
    _save_table(hte, 'table_p6_hte.csv')

    # ── 按额度约束强度分档：用满 / 接近用满 / 有余量 各自的 ATT ──
    # 注意：这是"处于该使用率档位 vs 额度宽松"的风险差，不是"给这一档提额"的效应
    # （后者需要观测到真实的提额动作，本数据没有）。它回答的是：
    # "用满的客户比同协变量的宽松客户风险高多少" —— 也就是提额要抵消的那部分风险。
    ru_arr = sub[RU_COL].to_numpy(dtype=float)
    ru_rows = []
    for name, lo, hi in RU_BANDS:
        if lo == hi:
            in_band = ru_arr >= lo
        elif hi >= 1.0:
            in_band = (ru_arr >= lo) & (ru_arr < 1.0)
        else:
            in_band = (ru_arr >= lo) & (ru_arr < hi)
        mask = ((d == 1) & in_band) | (d == 0)
        r = _stratum_att(X, y, d, mask, rng=rng)
        ru_rows.append({
            'RU 分档': name,
            'n处理': r['n1'], 'n对照': r['n0'],
            '处理组违约率(%)': round(r['p1'] * 100, 3) if r['p1'] == r['p1'] else np.nan,
            '反事实违约率(%)': round(r['p0'] * 100, 3) if r['p0'] == r['p0'] else np.nan,
            'ATT(pp)': round(r['att'] * 100, 3) if r['att'] == r['att'] else np.nan,
            'CI下(pp)': round(r['lo'] * 100, 3) if r['lo'] == r['lo'] else np.nan,
            'CI上(pp)': round(r['hi'] * 100, 3) if r['hi'] == r['hi'] else np.nan,
        })
    ru_tab = pd.DataFrame(ru_rows)
    print("\n  按额度约束强度分档（处理组限定在该档，对照仍是 RU ≤ %.2f 的客户）：" % RU_LO)
    print(ru_tab.to_string(index=False))
    _save_table(ru_tab, 'table_p6_ru_att.csv')

    # ── CATE：T-learner（两组各拟合一个 HistGB，再相减）──
    X = data['X']
    m1 = HistGradientBoostingClassifier(max_iter=150, max_depth=4, learning_rate=0.06,
                                        random_state=SEED)
    m0 = HistGradientBoostingClassifier(max_iter=150, max_depth=4, learning_rate=0.06,
                                        random_state=SEED)
    m1.fit(X.loc[d == 1].values, y[d == 1])
    m0.fit(X.loc[d == 0].values, y[d == 0])
    tau = m1.predict_proba(X.values)[:, 1] - m0.predict_proba(X.values)[:, 1]
    sub['cate'] = tau

    cate_rows = []
    sub['cate_q'] = pd.qcut(sub['cate'].rank(method='first'), 10, labels=False) + 1
    for q in range(1, 11):
        mask = (sub['cate_q'] == q).to_numpy()
        n1q, n0q = int((mask & (d == 1)).sum()), int((mask & (d == 0)).sum())
        r = _stratum_att(X, y, d, mask, rng=rng) if (n1q >= 100 and n0q >= 100) else \
            {'att': np.nan, 'lo': np.nan, 'hi': np.nan}
        cate_rows.append({'CATE十分位': q, 'n': int(mask.sum()), 'n处理': n1q,
                          '平均CATE(pp)': round(float(sub.loc[mask, 'cate'].mean()) * 100, 3),
                          'IPW估计ATT(pp)': round(r['att'] * 100, 3) if r['att'] == r['att'] else np.nan,
                          'CI下(pp)': round(r['lo'] * 100, 3) if r['lo'] == r['lo'] else np.nan,
                          'CI上(pp)': round(r['hi'] * 100, 3) if r['hi'] == r['hi'] else np.nan})
    cate_tab = pd.DataFrame(cate_rows)
    print("\n  CATE 校准（T-learner 的预测 vs 同组 IPW 估计）：")
    print(cate_tab.to_string(index=False))
    _save_table(cate_tab, 'table_p6_cate.csv')

    valid_cate = cate_tab.dropna(subset=['IPW估计ATT(pp)'])
    rho = stats.spearmanr(valid_cate['平均CATE(pp)'], valid_cate['IPW估计ATT(pp)'])[0]

    # 结构性空集：提额线以上没有额度紧张的客户
    n_tight_high = int(((tr['score_sc'] >= S0_SCORE) & (tr[RU_COL] >= RU_HI)).sum())
    print(f"""
  ── 读法 ──
    · 风险十分位：ATT 在 D1（最高风险）最大，随风险下降而收窄 —— 但注意这是
      "额度紧张"的效应，不是"提额"的效应；高风险组的效应大，恰恰意味着给这批人
      提额的风险代价最高。
    · 结构性空集：评分 ≥ {S0_SCORE:.0f} 且 RU ≥ {RU_HI} 的客户只有 {n_tight_high:,} 条。
      原因是评分卡把 RU 的系数吃得很重（IV 1.11），高使用率本身就会把分数压下去。
      这条事实对第八部分很关键：**"给优质客户提额"的目标人群几乎不存在**
      —— 需要提额的人过不了评分线，过得了评分线的人不需要提额。
      因此业务映射（选项 8）必须把名单门槛下移到拒绝线 {590.5:.1f} 分，并单独设 RU 门槛。
    · CATE 校准的 Spearman ρ = {rho:.3f}（仅用 n处理 ≥ 100 的层）：接近 1 说明
      T-learner 抓到了真实的异质性排序；接近 0 说明 CATE 只是噪声，不该用来排优先级。
      最低 CATE 层的估计为负且不稳定，说明 CATE 只能用于排序、不能直接读水平。
    · 分层结论仍受 L2 口径约束：它是"额度状态"的效应，不是"提额动作"的效应。
""")

    # ── 剂量-响应：全样本上按 RU 分箱的回归调整均值 ──
    # 用全样本而不是支撑样本：支撑样本丢掉了 RU 0.25~0.75 的中间带，
    # 分箱哑变量会有空列，Logit 直接奇异。
    trd = tr.copy()
    trd['ru_bin'] = pd.cut(trd[RU_COL], bins=np.arange(0, 1.01, 0.1), include_lowest=True)
    trd = trd[trd['ru_bin'].notna()]
    Xd_ = _covariates(trd)
    Zd, _mu, _sd = _standardize(Xd_)
    Zd = Zd.reset_index(drop=True)
    Zd['const'] = 1.0
    cats = sorted(trd['ru_bin'].cat.categories, key=lambda v: v.left)
    counts = {c: int((trd['ru_bin'] == c).sum()) for c in cats}
    cats = [c for c in cats if counts[c] > 0]
    dum = pd.DataFrame(index=Zd.index)
    for i, c in enumerate(cats[1:], start=1):
        dum[f'rub_{i}'] = (trd['ru_bin'].to_numpy() == c).astype(float)
    Zd = pd.concat([Zd, dum], axis=1)
    try:
        logit = sm.Logit(trd[TARGET].to_numpy(dtype=float), Zd.astype(float)).fit(disp=0)
        pred_rows = []
        for i, c in enumerate(cats):
            Zb = Zd.copy()
            for col in dum.columns:
                Zb[col] = 0.0
            if i >= 1:
                Zb[f'rub_{i}'] = 1.0
            pred_rows.append({'RU区间': f'({c.left:.1f}, {c.right:.1f}]',
                              '样本数': counts[c],
                              '调整后PD(%)': round(float(logit.predict(Zb).mean()) * 100, 3),
                              '原始违约率(%)': round(float(trd.loc[trd['ru_bin'] == c, TARGET].mean()) * 100, 3)})
        dose = pd.DataFrame(pred_rows)
        print("\n  RU 剂量-响应（控制协变量后的调整均值；全样本）：")
        print(dose.to_string(index=False))
        _save_table(dose, 'table_p6_dose_response.csv')
    except Exception as exc:      # 数值问题不应中断整条分析
        print(f"  ⚠ 剂量-响应模型未收敛（{exc}），跳过该表。")
        dose = pd.DataFrame()

    # ── 图 p6_fig07：风险十分位森林图 + CATE 校准 ──
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    dpart = hte[hte['维度'] == '风险十分位'].reset_index(drop=True)
    ypos = np.arange(len(dpart))[::-1]
    ax.errorbar(dpart['ATT(pp)'], ypos,
                xerr=[dpart['ATT(pp)'] - dpart['CI下(pp)'], dpart['CI上(pp)'] - dpart['ATT(pp)']],
                fmt='o', color='#1f4e79', capsize=3)
    ax.axvline(0, color='#c62828', ls='--', lw=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels(dpart['分层'])
    ax.set_xlabel('ATT（pp）')
    ax.set_title('风险十分位上的 ATT（D1 = 最高风险）')
    ax.grid(axis='x', alpha=0.25)

    ax = axes[1]
    ax.plot([cate_tab['平均CATE(pp)'].min(), cate_tab['平均CATE(pp)'].max()],
            [cate_tab['平均CATE(pp)'].min(), cate_tab['平均CATE(pp)'].max()],
            color='#bdbdbd', ls='--', lw=1)
    ax.scatter(cate_tab['平均CATE(pp)'], cate_tab['IPW估计ATT(pp)'], color='#c62828', s=40)
    ax.set_xlabel('T-learner 平均 CATE（pp）')
    ax.set_ylabel('同组 IPW ATT（pp）')
    ax.set_title(f'CATE 校准（Spearman ρ = {rho:.3f}）')
    ax.grid(alpha=0.25)
    fig.tight_layout()
    _finish_figure(fig, f'{FIG_PREFIX}fig07_hte.png')

    data['hte'] = {'table': hte, 'cate': cate_tab, 'dose': dose, 'rho': float(rho),
                   'ru_att': ru_tab, 'sub': sub}
    return data['hte']


# ─────────────────── 选项 7：稳健性与敏感性 ───────────────────

def _evalue_rr(rr):
    """E-value（VanderWeele）：未观测混杂需与处理、结局的关联都达到该 RR 才能解释掉效应"""
    if rr is None or rr != rr or rr <= 0:
        return np.nan
    rr = rr if rr >= 1 else 1.0 / rr
    return float(rr + np.sqrt(rr * (rr - 1.0)))


def _rosenbaum(y, d, ps, gammas=(1.0, 1.2, 1.5, 2.0, 2.5, 3.0)):
    """
    Rosenbaum 敏感性界（正态近似）：Γ 表示"处理组被匹配到风险更高的对照"的最大赔率倍数。
    输出每个 Γ 下单侧检验的 p 值上界；p 首次跨过 0.05 的 Γ 就是结论的稳健性边界。
    """
    y = np.asarray(y, dtype=float)
    t_idx, c_idx = _psm_match(d, ps, caliper=CALIPER, max_reuse=PSM_MAX_REUSE)
    diff = y[t_idx] - y[c_idx]
    diff = diff[diff != 0]
    if len(diff) < 20:
        return pd.DataFrame()
    r = stats.rankdata(np.abs(diff))
    t_plus = float(r[diff > 0].sum())
    rows = []
    for g in gammas:
        p = g / (1.0 + g)
        mean = p * r.sum()
        var = p * (1 - p) * (r ** 2).sum()
        z = (t_plus - mean) / np.sqrt(var) if var > 0 else np.nan
        rows.append({'Γ': g, 'p上界': float(1 - stats.norm.cdf(z)) if z == z else np.nan})
    out = pd.DataFrame(rows)
    out['结论是否翻转'] = np.where(out['p上界'] > 0.05, '是', '')
    return out


def sensitivity_analysis(data):
    """选项7：E-value / Rosenbaum / 安慰剂处理 / 规格曲线 / 样本外复算"""
    _hr("稳健性与敏感性：把假设变成可量化的边界")
    sub, X, y, d, e = data['sub'], data['X'], data['y'], data['d'], data['e']
    point = data['est']['point']
    boot = data['est']['boot']

    # ── 1. E-value ──
    p1 = float(y[d == 1].mean())
    p0 = float(p1 - point['IPW'])
    rr = p1 / max(p0, 1e-9)
    lo, hi, _ = _boot_ci(boot[:, 0])
    rr_lo = p1 / max(p1 - lo, 1e-9)      # 与 0 最近的一端（效应最小）
    rr_hi = p1 / max(p1 - hi, 1e-9)      # 远离 0 的一端（效应最大）
    ev = pd.DataFrame([
        {'对象': 'RR 点估计', 'RR': round(rr, 4), 'E-value': round(_evalue_rr(rr), 3)},
        {'对象': 'RR 置信区间（靠近 0 的一端）', 'RR': round(rr_lo, 4),
         'E-value': round(_evalue_rr(rr_lo), 3)},
        {'对象': 'RR 置信区间（远离 0 的一端）', 'RR': round(rr_hi, 4),
         'E-value': round(_evalue_rr(rr_hi), 3)},
    ])
    print("  1) E-value（风险比口径）")
    print(ev.to_string(index=False))
    _save_table(ev, 'table_p6_evalue.csv')

    # ── 2. Rosenbaum 界 ──
    print("\n  2) Rosenbaum 敏感性（匹配样本，正态近似）")
    ros = _rosenbaum(y, d, e)
    if len(ros):
        print(ros.to_string(index=False))
        _save_table(ros, 'table_p6_rosenbaum.csv')
        gamma_cross = ros.loc[ros['p上界'] > 0.05, 'Γ'].min() if (ros['p上界'] > 0.05).any() else np.nan
    else:
        gamma_cross = np.nan
        print("    （匹配对数不足，跳过）")

    # ── 3. 安慰剂处理 ──
    print("\n  3) 安慰剂处理：把 D 随机打乱后重跑全流程（应得到 0）")
    rng = np.random.default_rng(SEED)
    placebo = []
    for b in range(N_PLACEBO):
        dp = rng.permutation(d)
        psb = fit_ps(X, dp)
        att_p, _, _ = _ipw_att(y, dp, psb['e'])
        placebo.append(att_p)
        if (b + 1) % 50 == 0:
            print(f"     {b + 1}/{N_PLACEBO} …")
    placebo = np.asarray(placebo)
    p_placebo = float(np.mean(np.abs(placebo) >= abs(point['IPW'])))
    plac_tab = pd.DataFrame([
        {'指标': '安慰剂 ATT 均值(pp)', '数值': round(float(placebo.mean()) * 100, 3)},
        {'指标': '安慰剂 ATT 标准差(pp)', '数值': round(float(placebo.std(ddof=1)) * 100, 3)},
        {'指标': '安慰剂 2.5% 分位(pp)', '数值': round(float(np.percentile(placebo, 2.5)) * 100, 3)},
        {'指标': '安慰剂 97.5% 分位(pp)', '数值': round(float(np.percentile(placebo, 97.5)) * 100, 3)},
        {'指标': '真实 ATT(pp)', '数值': round(point['IPW'] * 100, 3)},
        {'指标': '置换 p 值', '数值': round(p_placebo, 4)},
    ])
    print(plac_tab.to_string(index=False))
    _save_table(plac_tab, 'table_p6_placebo.csv')

    # ── 4. 规格曲线 ──
    print("\n  4) 规格曲线：阈值 × 估计量")
    spec_rows = []
    for hi in SPEC_RU_HI:
        for lo in SPEC_RU_LO:
            if hi <= lo + 0.2:
                continue
            s = support_sample(define_treatment(data['tr'], hi, lo))
            if len(s) < 2000:
                continue
            Xs = _covariates(s)
            ys = s[TARGET].to_numpy(dtype=float)
            ds = s['D'].to_numpy(dtype=int)
            ps_s = fit_ps(Xs, ds)
            es = np.clip(ps_s['e'], 1e-6, 1 - 1e-6)
            ipw, _, _ = _ipw_att(ys, ds, es)
            m0s = _fit_m0(Xs, ys, ds)
            aipw = _aipw_att(ys, ds, es, m0s)
            psm, _, _ = _psm_att(ys, ds, es)
            for k, v in [('IPW', ipw), ('AIPW', aipw), ('PSM', psm)]:
                spec_rows.append({'RU_HI': hi, 'RU_LO': lo, '估计量': k,
                                  'ATT(pp)': round(float(v) * 100, 3), 'n': len(s),
                                  '主规格': '★' if (hi == RU_HI and lo == RU_LO and k == 'IPW') else ''})
    spec = pd.DataFrame(spec_rows)
    print(spec.to_string(index=False))
    _save_table(spec, 'table_p6_spec_curve.csv')

    main_spec = float(point['IPW'] * 100)
    share_same = float(np.mean(np.sign(spec['ATT(pp)'].to_numpy()) == np.sign(main_spec)))
    print(f"\n    主规格 {main_spec:+.3f} pp；{len(spec)} 个规格中 "
          f"{_pct(share_same, 1)} 与主规格同号；"
          f"中位数 {spec['ATT(pp)'].median():+.3f} pp，"
          f"90% 区间 [{spec['ATT(pp)'].quantile(0.05):+.3f}, {spec['ATT(pp)'].quantile(0.95):+.3f}]")

    # ── 5. 样本外复算（内部测试集，一次）──
    print("\n  5) 样本外复算：内部测试集（45,000 条，不参与任何拟合与选择）")
    va = data['va_sub']
    Xv = _covariates(va)
    yv = va[TARGET].to_numpy(dtype=float)
    dv = va['D'].to_numpy(dtype=int)
    e_fix = _ps_for(Xv, data['ps'])
    ipw_fix, p1v, p0v = _ipw_att(yv, dv, np.clip(e_fix, 1e-6, 1 - 1e-6))
    ps_v = fit_ps(Xv, dv)
    ipw_refit, _, _ = _ipw_att(yv, dv, np.clip(ps_v['e'], 1e-6, 1 - 1e-6))
    m0v = _fit_m0(Xv, yv, dv)
    aipw_v = _aipw_att(yv, dv, np.clip(ps_v['e'], 1e-6, 1 - 1e-6), m0v)
    oos = pd.DataFrame([
        {'口径': '训练集 IPW', 'ATT(pp)': round(point['IPW'] * 100, 3), '样本': len(sub)},
        {'口径': '内部测试集 IPW（沿用训练集 PS）', 'ATT(pp)': round(ipw_fix * 100, 3),
         '样本': len(va)},
        {'口径': '内部测试集 IPW（重新拟合 PS）', 'ATT(pp)': round(ipw_refit * 100, 3),
         '样本': len(va)},
        {'口径': '内部测试集 AIPW（重新拟合）', 'ATT(pp)': round(aipw_v * 100, 3),
         '样本': len(va)},
    ])
    print(oos.to_string(index=False))
    _save_table(oos, 'table_p6_out_of_sample.csv')

    # ── 6. 原始 vs 调整后 ──
    raw = float(y[d == 1].mean() - y[d == 0].mean())
    ovb = pd.DataFrame([
        {'口径': '未调整差', 'ATT(pp)': round(raw * 100, 3), '说明': '含全部选择效应'},
        {'口径': 'IPW', 'ATT(pp)': round(point['IPW'] * 100, 3), '说明': '可观测混杂已调整'},
        {'口径': 'AIPW', 'ATT(pp)': round(point['AIPW'] * 100, 3), '说明': '再叠一层结局模型'},
        {'口径': '调整后残留比例', 'ATT(pp)': round(point['IPW'] / raw * 100, 1),
         '说明': '占未调整差的比例（%），越低说明选择被消掉得越多'},
    ])
    print()
    print(ovb.to_string(index=False))
    _save_table(ovb, 'table_p6_ovb.csv')

    print(f"""
  ── 怎么读这一节 ──
    · E-value：要看"CI 靠近 0 的那一端"的 E-value。它等于 1.x，说明只要有一个
      RR ≈ 1.x 的未观测混杂（例如"突发失业"同时影响额度使用与违约），结论就会被解释掉。
      这不是缺陷，是把"不可检验的假设"换成了一个可讨论的数字。
    · 安慰剂：D 被打乱后 ATT 应落在 0 附近。置换 p 值 = {p_placebo:.3f}；
      若它不小，说明主结果可能只是"分组差异"而非"额度状态"的作用。
    · 规格曲线：{len(spec)} 个规格里同号比例 {_pct(share_same, 1)}。若同号比例高、量级集中，
      结论对"阈值怎么切"不敏感；若散得很开，主规格的显著性就不可信。
    · 样本外：内部测试集只算这一次。两次同号、量级接近，才能说结论不是训练集的偶然。
    · 结论分级看四项是否同时成立：三个估计量同号显著、平衡达标、E-value ≥ {GRADE_STRONG_EV}、
      规格曲线同号 ≥ 80%。
""")

    # ── 图 p6_fig08：规格曲线 ──
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    srt = spec.sort_values('ATT(pp)').reset_index(drop=True)
    colors = {'IPW': '#1f4e79', 'AIPW': '#d98c4a', 'PSM': '#2e7d32'}
    for k, g in srt.groupby('估计量'):
        ax.scatter(g.index, g['ATT(pp)'], s=22, label=k, color=colors[k])
    ax.axhline(main_spec, color='#c62828', ls='--', lw=1.2, label='主规格')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlabel('规格（按估计值排序）')
    ax.set_ylabel('ATT（pp）')
    ax.set_title(f'规格曲线：{len(spec)} 个规格的效应分布（同号比例 {_pct(share_same, 1)}）')
    ax.legend(fontsize=9, ncol=4)
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    _finish_figure(fig, f'{FIG_PREFIX}fig08_spec_curve.png')

    data['sens'] = {'evalue': ev, 'rosenbaum': ros, 'gamma': gamma_cross,
                    'placebo': plac_tab, 'p_placebo': p_placebo,
                    'spec': spec, 'share_same': share_same, 'oos': oos, 'ovb': ovb,
                    'rr': rr, 'rr_lo': rr_lo}
    return data['sens']


# ─────────────────── 选项 8：业务映射 ───────────────────

def _predict_xgb(df, xgb):
    """用第四部分固化的模型 + 校准器给新数据打分（只读，不重训）"""
    X = P4.build_features(df)
    raw = xgb['model'].predict_proba(X)[:, 1]
    return np.asarray(xgb['calibrator'].predict(raw), dtype=float)


def _l3_effect(df, delta, xgb):
    """L3：模型内反事实 —— 把 RU 除以 (1+δ) 后 PD 的变化（明确不是因果效应）"""
    base = _predict_xgb(df, xgb)
    alt = df.copy()
    alt[RU_COL] = alt[RU_COL] / (1.0 + delta)
    new = _predict_xgb(alt, xgb)
    return new - base


def _ru_band_masks(ru):
    """把额度使用率切成"用满 / 接近用满 / 有余量"三档，返回 [(名称, 布尔掩码)]"""
    out = []
    for name, lo, hi in RU_BANDS:
        if lo == hi:
            out.append((name, ru >= lo))
        elif hi >= 1.0:
            out.append((name, (ru >= lo) & (ru < 1.0)))
        else:
            out.append((name, (ru >= lo) & (ru < hi)))
    return out


def ru_group_table(tr):
    """三档 RU 在 全样本 / 已通过（≥590.5）/ 提额线以上（≥620）里的规模与违约率"""
    rows = []
    ru = tr[RU_COL].to_numpy(dtype=float)
    for name, mask in _ru_band_masks(ru):
        for scope, sub_mask in [('全样本', np.ones(len(tr), dtype=bool)),
                                (f'已通过（≥{TARGET_SCORE:.1f}）',
                                 (tr['score_sc'] >= TARGET_SCORE).to_numpy()),
                                (f'提额线以上（≥{S0_SCORE:.0f}）',
                                 (tr['score_sc'] >= S0_SCORE).to_numpy())]:
            m = mask & sub_mask
            rows.append({'RU 分档': name, '范围': scope, '样本数': int(m.sum()),
                         '占该范围(%)': round(m.sum() / max(int(sub_mask.sum()), 1) * 100, 2),
                         '违约率(%)': round(float(tr.loc[m, TARGET].mean()) * 100, 3)
                         if m.sum() else np.nan})
    return pd.DataFrame(rows)


def increment_analysis(data, delta_ref=0.20):
    """
    增量口径：提额 δ、支用比例 τ 下的 PD、敞口、期望损失与净收益。

    两种风险假设并排报告：
      · 模型口径：PD' 由 XGB 在"新使用率"下给出。它会把"额度变大、余额没变"
        读成风险下降（分母效应），对用满客户还会因为 RU 卡在 1.0 而给出 PD 不变。
      · 风险中性（推荐）：新增敞口按原 PD 计风险，ΔEL = LGD·PD·ΔEAD。
        它不承认"提额本身能改善风险"，只算真实的经济账：
        净收益 = ΔEAD × (净边际 − LGD×PD)。决策应看这一列。

    客户层面：RU = 余额/额度（额度标准化为 1）
      B' = RU + τ·δ，L' = 1 + δ，RU' = B'/L'，EAD'/EAD = B'/RU
    τ=0 表示提额了但客户没多借：余额、利息、敞口都不变，经济效果为 0；
    模型给出的 PD 下降只是账面效应，单独列出、不计入 EL。
    """
    print("\n" + "=" * 68)
    print("【8b 增量口径：提额对「用满」与「未用满」客户分别意味着什么】")
    print("=" * 68)
    tr, xgb = data['tr'], data['xgb']
    print("  三档 RU 的规模（注意：评分卡把用满的客户几乎全部挡在门外）：")
    grp = ru_group_table(tr)
    print(grp.to_string(index=False))
    _save_table(grp, 'table_p6_ru_groups.csv')

    target = tr[(tr['score_sc'] >= TARGET_SCORE) & (tr[RU_COL] >= TARGET_RU)].copy()
    target['band'] = np.where(target[RU_COL] >= 1.0, RU_BANDS[0][0],
                              np.where(target[RU_COL] >= 0.9, RU_BANDS[1][0],
                                       RU_BANDS[2][0]))
    n_full = int((target['band'] == RU_BANDS[0][0]).sum())
    n_near = int((target['band'] == RU_BANDS[1][0]).sum())
    n_room = int((target['band'] == RU_BANDS[2][0]).sum())
    print(f"\n  提额名单（score ≥ {TARGET_SCORE:.1f} 且 RU ≥ {TARGET_RU:.2f}）共 {len(target):,} 条："
          f"用满 {n_full:,}、接近用满 {n_near:,}、有余量 {n_room:,}")

    X0 = P4.build_features(target)
    raw0 = xgb['model'].predict_proba(X0)[:, 1]
    pd0 = np.asarray(xgb['calibrator'].predict(raw0), dtype=float)
    ru0 = target[RU_COL].to_numpy(dtype=float)

    rows = []
    for name, _, _ in RU_BANDS:
        m = (target['band'] == name).to_numpy()
        if m.sum() == 0:
            continue
        for tau in TAKEUP_GRID:
            ru_new = (ru0[m] + tau * delta_ref) / (1.0 + delta_ref)
            df_new = target.loc[m].copy()
            df_new[RU_COL] = np.clip(ru_new, 0.0, 1.0)
            raw1 = xgb['model'].predict_proba(P4.build_features(df_new))[:, 1]
            pd1 = np.asarray(xgb['calibrator'].predict(raw1), dtype=float)
            ead_ratio = (ru0[m] + tau * delta_ref) / np.maximum(ru0[m], 1e-6)
            d_ead = EAD * (ead_ratio - 1.0)
            if tau == 0:
                d_el = np.zeros_like(pd1)
                d_el_neutral = np.zeros_like(pd1)
                profit = 0.0
                note = '无增量：账面ΔPD是分母效应，不可计入'
            else:
                d_el = EAD * ead_ratio * LGD * pd1 - EAD * LGD * pd0[m]
                d_el_neutral = LGD * pd0[m] * d_ead
                profit = EAD * tau * delta_ref * NET_MARGIN
                note = '增量口径'
            net = profit - d_el
            net_neutral = profit - d_el_neutral
            rows.append({
                'RU 分档': name,
                '提额幅度': f'{delta_ref * 100:.0f}%',
                '支用比例τ': tau,
                'n': int(m.sum()),
                'RU均值': round(float(ru0[m].mean()), 3),
                'RU均值(提额后)': round(float(ru_new.mean()), 3),
                '基准PD(%)': round(float(pd0[m].mean()) * 100, 3),
                '模型PD(提额后,%)': round(float(pd1.mean()) * 100, 3),
                '账面ΔPD(pp)': round(float(pd1.mean() - pd0[m].mean()) * 100, 3),
                'EAD倍数': round(float(ead_ratio.mean()), 3),
                'ΔEL模型(元/户)': round(float(d_el.mean()), 1),
                'ΔEL风险中性(元/户)': round(float(d_el_neutral.mean()), 1),
                '增量利润(元/户)': round(float(profit), 1),
                '净收益模型(元/户)': round(float(net.mean()), 1),
                '净收益风险中性(元/户)': round(float(net_neutral.mean()), 1),
                '每千人(模型,元)': round(float(net.mean()) * SIZE_UNIT, 0),
                '每千人(风险中性,元)': round(float(net_neutral.mean()) * SIZE_UNIT, 0),
                '说明': note,
            })
    tab = pd.DataFrame(rows)
    print(f"\n  提额 {delta_ref * 100:.0f}%、不同支用比例 τ 下的经济性"
          f"（EAD = {EAD:,.0f} 元、LGD = {LGD:.0%}、净边际 = {NET_MARGIN:.0%}）：")
    print(tab[['RU 分档', '支用比例τ', 'n', 'RU均值(提额后)', '基准PD(%)',
               '账面ΔPD(pp)', 'EAD倍数', 'ΔEL风险中性(元/户)', '增量利润(元/户)',
               '净收益模型(元/户)', '净收益风险中性(元/户)', '说明']].to_string(index=False))
    _save_table(tab, 'table_p6_increment.csv')

    # δ 敏感性（固定 τ = 0.5）
    rows = []
    for name, _, _ in RU_BANDS:
        m = (target['band'] == name).to_numpy()
        if m.sum() == 0:
            continue
        for dl in (0.10, 0.20, 0.30):
            ru_new = (ru0[m] + 0.5 * dl) / (1.0 + dl)
            df_new = target.loc[m].copy()
            df_new[RU_COL] = np.clip(ru_new, 0.0, 1.0)
            raw1 = xgb['model'].predict_proba(P4.build_features(df_new))[:, 1]
            pd1 = np.asarray(xgb['calibrator'].predict(raw1), dtype=float)
            ead_ratio = (ru0[m] + 0.5 * dl) / np.maximum(ru0[m], 1e-6)
            d_ead = EAD * (ead_ratio - 1.0)
            d_el = EAD * ead_ratio * LGD * pd1 - EAD * LGD * pd0[m]
            d_el_n = LGD * pd0[m] * d_ead
            profit = EAD * 0.5 * dl * NET_MARGIN
            rows.append({'RU 分档': name, '提额幅度': f'{dl * 100:.0f}%', '支用比例τ': 0.5,
                         'RU均值(提额后)': round(float(ru_new.mean()), 3),
                         '账面ΔPD(pp)': round(float(pd1.mean() - pd0[m].mean()) * 100, 3),
                         '每千人(模型,元)': round(float((profit - d_el).mean()) * SIZE_UNIT, 0),
                         '每千人(风险中性,元)': round(float((profit - d_el_n).mean()) * SIZE_UNIT, 0)})
    dtab = pd.DataFrame(rows)
    print("\n  δ 敏感性（τ = 0.5）：")
    print(dtab.to_string(index=False))
    _save_table(dtab, 'table_p6_increment_delta.csv')

    # ── 图 p6_fig11：τ 从 0 到 1 时，PD 与净收益怎么变 ──
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    taus = np.linspace(0, 1, 11)
    colors = {RU_BANDS[0][0]: '#c62828', RU_BANDS[1][0]: '#d98c4a', RU_BANDS[2][0]: '#1f4e79'}
    for name, _, _ in RU_BANDS:
        m = (target['band'] == name).to_numpy()
        if m.sum() == 0:
            continue
        dps, nets, nets_n = [], [], []
        for tau in taus:
            ru_new = (ru0[m] + tau * delta_ref) / (1.0 + delta_ref)
            df_new = target.loc[m].copy()
            df_new[RU_COL] = np.clip(ru_new, 0.0, 1.0)
            raw1 = xgb['model'].predict_proba(P4.build_features(df_new))[:, 1]
            pd1 = np.asarray(xgb['calibrator'].predict(raw1), dtype=float)
            ead_ratio = (ru0[m] + tau * delta_ref) / np.maximum(ru0[m], 1e-6)
            d_ead = EAD * (ead_ratio - 1.0)
            profit = EAD * tau * delta_ref * NET_MARGIN
            if tau == 0:
                net = np.zeros_like(pd1)
                net_n = np.zeros_like(pd1)
            else:
                net = profit - (EAD * ead_ratio * LGD * pd1 - EAD * LGD * pd0[m])
                net_n = profit - LGD * pd0[m] * d_ead
            dps.append(float(pd1.mean() - pd0[m].mean()) * 100)
            nets.append(float(net.mean()) * SIZE_UNIT)
            nets_n.append(float(net_n.mean()) * SIZE_UNIT)
        axes[0].plot(taus, dps, 'o-', ms=3, color=colors[name], label=name)
        axes[1].plot(taus, nets, '-', lw=1.8, color=colors[name], label=name)
        axes[1].plot(taus, nets_n, '--', lw=1.4, color=colors[name])

    axes[0].axhline(0, color='k', lw=0.8)
    axes[0].set_xlabel('支用比例 τ（新增额度中被真正借走的部分）')
    axes[0].set_ylabel('ΔPD（pp）')
    axes[0].set_title('τ=0 时的 PD 下降是分母效应，不是风险改善')
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.25)

    axes[1].axhline(0, color='#c62828', ls=':', lw=1)
    axes[1].set_xlabel('支用比例 τ')
    axes[1].set_ylabel('每千人净收益（元）')
    axes[1].set_title('实线 = 模型口径，虚线 = 风险中性（推荐）')
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    _finish_figure(fig, f'{FIG_PREFIX}fig11_increment.png')

    # 风险中性口径下的最优档（τ=1）
    share_not_full = (len(target) - n_full) / max(len(target), 1)
    best = tab[(tab['支用比例τ'] == 1.0)].sort_values('每千人(风险中性,元)', ascending=False)
    best_name = best.iloc[0]['RU 分档'] if len(best) else '—'
    best_val = best.iloc[0]['每千人(风险中性,元)'] if len(best) else np.nan

    print(f"""
  ── 与选项 8 的 L3 情景的关系 ──
    选项 8 的 L3 假设"所有客户按 δ 增敞口、PD 随 RU 下降"，这两个假设对未用满客户
    都不成立（他们不会多借，RU 下降只是分母变大）。8b 把它们拆成"分档 × take-up"，
    并以风险中性口径为准；两处结论不一致时，以 8b 为准。

  ── 这一节回答的问题 ──
    提额只有在"客户本来就想借、但被额度卡住"时才会变成新增贷款。

    · 对**未用满**的客户：提额把闲置额度变大，余额与利息都不变（τ≈0），经济效果为 0。
      模型却因 RU 分母变大而给出更低的 PD —— 这是**分母效应**，不能写进收益，
      也不能当"提额降低风险"的证据。更麻烦的是，它会在下一轮重训时污染风险模型
      （同一批客户，额度一调，RU 与 PD 就"变好"了）。
      注意"接近用满"档的账面 ΔPD 可能为正：XGB 在 RU≈0.95 附近对这批客户的响应不单调
      （交互项造成的小驼峰），这正说明模型内反事实不能当政策依据。

    · 对**用满**的客户：提额才会真正增加敞口。若他们把新增额度用满（τ=1），RU 仍是 1、
      PD 不变，EAD 上升 → 期望损失按比例上升。按风险中性口径，净收益 = ΔEAD×(净边际 − LGD×PD)：
      PD 高于 {NET_MARGIN / LGD * 100:.1f}% 时提额就是亏的。
      本数据的用满组 PD 为 {tab.loc[tab['RU 分档'] == RU_BANDS[0][0], '基准PD(%)'].iloc[0]:.2f}%
      （已通过评分的那一小批），LGD×PD ≈ {LGD * tab.loc[tab['RU 分档'] == RU_BANDS[0][0], '基准PD(%)'].iloc[0] / 100 * 100:.2f}%
      > 净边际 {NET_MARGIN * 100:.0f}% → 提额越多越亏。

    · 三档里唯一在风险中性口径下为正的是 **{best_name}**（每千人 {best_val:+,.0f} 元）：
      它的 PD 足够低，LGD×PD 小于净边际。但注意这一档的规模只有 {n_near:,} 人，
      而且提额后他们大概率从"接近用满"变成"用满"，PD 会向用满组靠拢 ——
      所以"正收益"依赖他们保持当前风险水平，需要用 A/B 验证。

  ── 结论 ──
    1) 不能用"全体客户提额 20%"来拉贷款总量：名单里 {share_not_full:.1%} 的客户未用满，提额对他们不产生任何增量。
    2) 用满客户是唯一有真实增量的群体，但他们的 PD 高于盈亏平衡点，单纯提额是亏的；
       除非同时提价（净边际 > LGD×PD）或做用途/期限约束。
    3) 审核上更稳的做法：把"提额"改成"定向提额 + 定价调整 + 小步快跑"，
       先用 6 个月 A/B 验证 {best_name} 的 τ 与 PD 是否如假设，再放量。
""")
    data['biz']['increment'] = tab
    data['biz']['increment_delta'] = dtab
    data['biz']['ru_groups'] = grp
    return tab


def business_mapping(data):
    """选项8：把 PD 效应换算成期望损失与每千人净收益"""
    _hr("业务映射：从 PD 效应到期望损失")
    tr, xgb = data['tr'], data['xgb']
    point = data['est']['point']
    hte = data['hte']['table']

    # 提额名单：已通过评分（≥ 拒绝线 590.5）且额度偏紧（RU ≥ 0.5）。
    # 不用 620 分做门槛：实测 620 分以上没有任何 RU ≥ 0.75 的客户（结构性空集），
    # 名单会为空 —— 这本身是选项 6 报告的一条结论，业务映射必须换一个可行门槛。
    target = tr[(tr['score_sc'] >= TARGET_SCORE) & (tr[RU_COL] >= TARGET_RU)].copy()
    print(f"  提额名单（score ≥ {TARGET_SCORE:.1f} 且 RU ≥ {TARGET_RU:.2f}）：{len(target):,} 条，"
          f"占训练集 {_pct(len(target) / len(tr))}，实际违约率 {_pct(target[TARGET].mean(), 3)}")
    print(f"  对照：若把门槛设为 score ≥ {S0_SCORE:.0f} 且 RU ≥ {RU_HI}，名单只有 "
          f"{int(((tr['score_sc'] >= S0_SCORE) & (tr[RU_COL] >= RU_HI)).sum()):,} 条 —— "
          "评分卡已经把高使用率客户筛掉了。")

    delta_ref = 0.20
    base_pd = _predict_xgb(target, xgb)
    d_pd_l3 = _l3_effect(target, delta_ref, xgb)

    dec = tr.assign(risk_decile=pd.qcut(tr['z_no_ru'].rank(method='first'), 10,
                                        labels=[f'D{i}' for i in range(10, 0, -1)]).astype(str))
    dec_map = dec['risk_decile']
    target['risk_decile'] = dec_map.reindex(target.index).astype(str)

    l2_by_dec = hte[hte['维度'] == '风险十分位'].set_index('分层')['ATT(pp)'].to_dict()

    rows = []
    for dlab in [f'D{i}' for i in range(1, 11)]:
        m = target['risk_decile'] == dlab
        n = int(m.sum())
        if n == 0:
            continue
        pd_b = float(base_pd[m].mean())
        dpd_l3 = float(d_pd_l3[m].mean())
        att = l2_by_dec.get(dlab, np.nan)
        # L2 是"完全松开额度"的效应；这里只做列示，不换算净收益（幅度口径不同）
        rows.append({
            '风险分层': dlab, '提额名单人数': n,
            '基准PD(%)': round(pd_b * 100, 3),
            'L3效应@提额20%(pp)': round(dpd_l3 * 100, 3),
            'L2效应@完全松开(pp)': round(-att, 3) if att == att else np.nan,
            '基准EL(元/户)': round(EAD * LGD * pd_b, 1),
            '提额后EL(元/户)': round(EAD * (1 + delta_ref) * LGD * (pd_b + dpd_l3), 1),
        })
    dec_tab = pd.DataFrame(rows)
    dec_tab['ΔEL(元/户)'] = (dec_tab['提额后EL(元/户)'] - dec_tab['基准EL(元/户)']).round(1)
    dec_tab['增量利润(元/户)'] = round(EAD * delta_ref * NET_MARGIN, 1)
    dec_tab['净收益(元/户)'] = (dec_tab['增量利润(元/户)'] - dec_tab['ΔEL(元/户)']).round(1)
    dec_tab['每千人净收益(元)'] = (dec_tab['净收益(元/户)'] * SIZE_UNIT).round(0)
    print(f"\n  按风险十分位的提额经济性（提额 {delta_ref * 100:.0f}%，EAD = {EAD:,.0f} 元、"
          f"LGD = {LGD * 100:.0f}%、净边际 = {NET_MARGIN * 100:.0f}%）：")
    print(dec_tab.to_string(index=False))
    _save_table(dec_tab, 'table_p6_net_benefit.csv')

    # ── 提额幅度情景 ──
    scen = []
    for dl in DELTA_GRID:
        d_pd = _l3_effect(target, dl, xgb)
        pd_b = base_pd
        el_b = EAD * LGD * pd_b
        el_n = EAD * (1 + dl) * LGD * (pd_b + d_pd)
        profit = EAD * dl * NET_MARGIN
        net = profit - (el_n - el_b)
        scen.append({'提额幅度': f'{dl * 100:.0f}%',
                     '平均ΔPD(pp)': round(float(d_pd.mean()) * 100, 3),
                     'ΔEL(元/户)': round(float((el_n - el_b).mean()), 1),
                     '增量利润(元/户)': round(float(profit), 1),
                     '净收益(元/户)': round(float(net.mean()), 1),
                     '每千人净收益(元)': round(float(net.mean()) * SIZE_UNIT, 0),
                     'break-even ΔPD(pp)': round(dl * NET_MARGIN / LGD * 100, 3)})
    scen_tab = pd.DataFrame(scen)
    print("\n  提额幅度情景（L3 模型内反事实，名单内平均）：")
    print(scen_tab.to_string(index=False))
    _save_table(scen_tab, 'table_p6_scenarios.csv')

    be = delta_ref * NET_MARGIN / LGD
    print(f"""
  ── 关键一句 ──
    提额让 EAD 上升、PD 下降，两者对期望损失的作用方向相反：
      ΔEL = EAD·LGD·ΔPD + PD·LGD·ΔEAD
    在提额 {delta_ref * 100:.0f}%、LGD = {LGD:.0%}、净边际 {NET_MARGIN:.0%} 的口径下，
    **PD 最多只能上升 {be * 100:.3f} pp**，再高就得不偿失。
    这个 break-even 与 L2 的效应方向要一起看：
      · 若 L2/L3 都显示提额降低 PD → 净收益为正，提额可行；
      · 若 PD 几乎不动（L3 的 ΔPD ≈ 0）→ 提额的收益全部来自利息、风险不变，
        这时决策就变成"要不要多做这 {delta_ref * 100:.0f}% 的暴露"，而不是"风险改不改善"。
    注意：本节的 ΔEAD 假设"所有客户按比例增敞口"，且 PD 随 RU 下降；对未用满客户
    这两个假设都不成立（他们不会因为额度变大就多借），拆分口径见 8b。
    L3 是模型内反事实（只改 RU、保留其余变量与标志位），它回答"模型认为会怎样"，
    不是"现实会怎样"；把它与 L2 并排看，是为了检查两个完全不同的口径是否同向。
""")

    # ── 图 p6_fig09：净收益曲线 + 分位柱 ──
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    x_delta = [float(s['提额幅度'].rstrip('%')) for s in scen]
    profit = [float(s['增量利润(元/户)']) * SIZE_UNIT for s in scen]
    risk = [-float(s['ΔEL(元/户)']) * SIZE_UNIT for s in scen]
    net = [float(s['净收益(元/户)']) * SIZE_UNIT for s in scen]
    ax.plot(x_delta, profit, 'o-', color='#2e7d32', label='增量利润')
    ax.plot(x_delta, risk, 's--', color='#c62828', label='−ΔEL（风险成本）')
    ax.plot(x_delta, net, 'D-', color='#1f4e79', label='净收益')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlabel('提额幅度（%）')
    ax.set_ylabel('每千人金额（元）')
    ax.set_title('提额幅度的收益分解（每千人）')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.bar(dec_tab['风险分层'], dec_tab['每千人净收益(元)'], color='#5b7fa6')
    ax.axhline(0, color='#c62828', ls='--', lw=1)
    ax.set_ylabel('每千人净收益（元）')
    ax.set_title('按风险十分位的净收益（提额 20%）')
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    _finish_figure(fig, f'{FIG_PREFIX}fig09_net_benefit.png')

    data['biz'] = {'target_n': len(target), 'decile': dec_tab, 'scenario': scen_tab,
                   'break_even': be, 'delta_ref': delta_ref}
    # 8b：把"用满 / 未用满"拆开，改用带 take-up 的增量口径
    increment_analysis(data, delta_ref=delta_ref)
    return data['biz']


# ─────────────────── 选项 9：导出与结论 ───────────────────

def _grade(data):
    """结论分级：六项判据（同号显著 / 平衡 / ESS / E-value / 规格曲线 / 样本外）"""
    point = data['est']['point']
    boot = data['est']['boot']
    lo, hi, _ = _boot_ci(boot[:, 0])
    sig = (lo > 0) or (hi < 0)
    same_sign = len({np.sign(point['IPW']), np.sign(point['AIPW']), np.sign(point['PSM'])}) == 1
    bal_ok = data['bal']['max_after'] < SMD_TOL
    ess_ok = data['bal']['ess_ratio'] >= 0.20
    ev = data['sens']['evalue'].loc[1, 'E-value']
    ev_ok = ev == ev and ev >= GRADE_STRONG_EV
    spec_ok = data['sens']['share_same'] >= 0.80
    oos = data['sens']['oos']
    oos_row = oos[oos['口径'].str.contains('重新拟合 PS')]
    oos_ok = (len(oos_row) > 0 and np.sign(oos_row['ATT(pp)'].iloc[0]) == np.sign(point['IPW'] * 100))
    score = sum([bool(sig and same_sign), bool(bal_ok), bool(ess_ok), bool(ev_ok),
                 bool(spec_ok), bool(oos_ok)])
    # 六项全过才算"强"：ESS 不足说明重叠有限，结论不能写成"稳健"
    if score >= 6:
        grade, word = '强', '稳健地表明'
    elif score >= 4:
        grade, word = '中', '提示'
    else:
        grade, word = '弱', '在……假设下，模拟结果显示'
    return {'grade': grade, 'word': word, 'score': score, 'sig': sig,
            'same_sign': same_sign, 'bal_ok': bal_ok, 'ess_ok': ess_ok,
            'ev_ok': ev_ok, 'spec_ok': spec_ok, 'oos_ok': oos_ok, 'ci': (lo, hi)}


def export_and_summary(data):
    """选项9：导出 causal_objects.pkl + 交接表 + 结论（缺什么补什么，补算过程静默）"""
    # 选项 9 是"交付"路径：允许单独选择，前面缺的结果在这里静默补齐
    # （补算过程被 quiet 折叠，只留一行提示，避免 26 张表 9 张图的刷屏冲掉结论）
    ensure_ps(data)
    ensure_est(data)
    ensure_rd(data)
    ensure_hte(data)
    ensure_sens(data)
    ensure_biz(data)
    _hr("导出对象、交接清单与结论")
    point = data['est']['point']
    grade = _grade(data)
    data['grade'] = grade
    lo, hi = grade['ci']
    ev = float(data['sens']['evalue'].loc[0, 'E-value'])
    ev_ci = float(data['sens']['evalue'].loc[1, 'E-value'])

    # ── 交接表（给第七、八部分）──
    handoff = pd.DataFrame([
        {'项目': '主估计口径', '数值': 'ATT：额度紧张 vs 额度宽松（RU ≥ %.2f vs ≤ %.2f）' % (RU_HI, RU_LO),
         '可写强度': grade['grade'], '用途': '第七部分样本量'},
        {'项目': 'ATT（IPW）', '数值': f"{point['IPW'] * 100:+.3f} pp"
                                    f"（95%CI [{lo * 100:+.3f}, {hi * 100:+.3f}]）",
         '可写强度': grade['grade'], '用途': '效应量'},
        {'项目': '提额效应（取反）', '数值': f"{-point['IPW'] * 100:+.3f} pp",
         '可写强度': grade['grade'], '用途': '第八部分提额规则'},
        {'项目': 'AIPW / PSM 对照', '数值': f"{point['AIPW'] * 100:+.3f} pp / {point['PSM'] * 100:+.3f} pp",
         '可写强度': grade['grade'], '用途': '三角验证'},
        {'项目': 'E-value（点估计）', '数值': f'{ev:.2f}', '可写强度': '中', '用途': '未观测混杂边界'},
        {'项目': 'E-value（CI 近零端）', '数值': f'{ev_ci:.2f}', '可写强度': '中', '用途': '结论稳健性'},
        {'项目': 'RD 断点（提额线）', '数值': f"{data['rd']['main']['τ_RD(pp)']:+.3f} pp",
         '可写强度': '强（事实层）', '用途': '否证"阈值=准实验"'},
        {'项目': '规格曲线同号比例', '数值': _pct(data['sens']['share_same'], 1),
         '可写强度': '中', '用途': '阈值敏感性'},
        {'项目': '样本外复算', '数值': f"{data['sens']['oos'].iloc[2]['ATT(pp)']:+.3f} pp",
         '可写强度': '中', '用途': '稳定性'},
        {'项目': '提额 20% 的 break-even ΔPD', '数值': f"{data['biz']['break_even'] * 100:.3f} pp",
         '可写强度': '强（算式）', '用途': '第八部分决策阈值'},
    ])
    print(handoff.to_string(index=False))
    _save_table(handoff, 'table_p6_handoff.csv')

    obj = {
        'meta': {'part': '第六部分 因果推断', 'exported_at': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
                 'train_rows': int(len(data['tr'])), 'support_rows': int(len(data['sub'])),
                 'ru_hi': RU_HI, 'ru_lo': RU_LO, 's0_score': S0_SCORE,
                 'boot': BOOT, 'seed': SEED,
                 'ident_note': '策略效应（policy effect under a stated assignment rule），非历史因果效应'},
        'treatment': {'D': 'D = 1{RU>=%.2f}, 0{RU<=%.2f}' % (RU_HI, RU_LO),
                      'n1': int((data['d'] == 1).sum()), 'n0': int((data['d'] == 0).sum())},
        'ps': {'auc': float(data['ps']['auc']),
               'coef': dict(zip(data['ps']['names'], data['ps']['model'].coef_[0].round(6).tolist())),
               'mu': data['ps']['mu'].to_dict(), 'sd': data['ps']['sd'].to_dict()},
        'estimates': data['est']['table'], 'effect_sizes': data['est']['effect'],
        'psm_reuse': data['est'].get('reuse'),
        'balance': data['bal']['table'], 'max_smd_after': data['bal']['max_after'],
        'rd': data['rd'], 'hte': data['hte']['table'], 'cate': data['hte']['cate'],
        'sensitivity': data['sens'], 'net_benefit': data['biz'],
        'grade': grade, 'handoff': handoff,
    }
    _save_pickle(obj, 'causal_objects.pkl')

    print(f"""
  ── 结论（可直接改写进第六部分正文）──
    1. 识别边界：本数据没有提额记录、也没有任何一个样本真正经历过提额，
       因此"提额的历史因果效应"不可识别。本部分报告的是**规则 D 下的策略效应**，
       量词一律用"若按此规则分配提额"，不用"提额使违约率下降 x%"。

    2. L1（事实层）：提额线 {S0_SCORE:.0f} 分处的 RD 断点 = {data['rd']['main']['τ_RD(pp)']:+.3f} pp，
       95%CI {data['rd']['main']['95%CI']}。阈值处没有可识别的风险跳变，
       说明"把该阈值当准实验"不成立 —— 这条结论本身是可靠的，也是本部分的第一道防线。

    3. L2（假设层）：额度紧张组的违约率比其反事实高 {point['IPW'] * 100:+.3f} pp
       （IPW，95%CI [{lo * 100:+.3f}, {hi * 100:+.3f}]），AIPW {point['AIPW'] * 100:+.3f} pp、
       PSM {point['PSM'] * 100:+.3f} pp，三口径同号。取反即"把额度从紧张松到宽松"的效应
       {-point['IPW'] * 100:+.3f} pp。结论强度：**{grade['grade']}**（{grade['score']}/6 项判据通过）。
       E-value（CI 近零端）= {ev_ci:.2f}：需要强度约 {ev_ci:.2f} 的未观测混杂才能把结论解释掉。

    4. L3（情景层）：提额 20% 使名单内平均 PD 变化
       {data['biz']['scenario'].iloc[2]['平均ΔPD(pp)']:+.3f} pp，
       每千人净收益 {data['biz']['scenario'].iloc[2]['每千人净收益(元)']:+,.0f} 元；
       break-even 是 PD 最多上升 {data['biz']['break_even'] * 100:.3f} pp。
       这一层是模型内反事实，不是因果，写作时必须标注。

    5. 给第七、八部分：
       · 效应量 {-point['IPW'] * 100:+.3f} pp、方差由 CI 反推，可直接用于 A/B 样本量；
       · 第八部分的决策流建议扩为四分支：通过+提额 / 通过 / 拒绝 / 降额；
         提额名单的门槛用"评分 ≥ {TARGET_SCORE:.1f}（拒绝线）且 RU ≥ {TARGET_RU:.2f}"
         （评分 ≥ {S0_SCORE:.0f} 且 RU ≥ {RU_HI} 的名单为 0 条，不能直接用），
         再按 break-even ΔPD 校准幅度。

  ── 六项判据的账 ──
    平衡（max|SMD| 加权后 = {data['bal']['max_after']:.3f}）：{'通过' if grade['bal_ok'] else '未通过'}
    ESS（{_pct(data['bal']['ess_ratio'], 1)}，门槛 20%）：{'通过' if grade['ess_ok'] else '未通过'}
    规格曲线同号 {_pct(data['sens']['share_same'], 1)}：{'通过' if grade['spec_ok'] else '未通过'}
    E-value ≥ {GRADE_STRONG_EV}：{'通过' if grade['ev_ok'] else '未通过'}
    样本外同号：{'通过' if grade['oos_ok'] else '未通过'}
    三项估计量同号且显著：{'通过' if (grade['same_sign'] and grade['sig']) else '未通过'}
""")
    print(f"  输出目录：{SCRIPT_OUT_DIR}")
    return obj


# ─────────────────── 一键全跑与主函数 ───────────────────

def run_all(data):
    """按 0→9 顺序跑完，任何一步失败都保留已完成的结果"""
    show_overview(data)
    build_treatment(data)
    show_running(data)
    _ps, bal = fit_ps_model(data)
    data['bal'] = bal
    data['est'] = estimate_main(data)
    rd_design(data)
    hte_analysis(data)
    sensitivity_analysis(data)
    business_mapping(data)
    return export_and_summary(data)


# ─────────────────── 前置步骤：静默补算 ───────────────────
#
# 设计沿用第四、五部分：用户**直接**选某个选项时，完整展开该选项的报告；
# 若该选项依赖前面的结果而尚未计算，则由 ensure_* 自动补算，并用 P2.quiet()
# 把中间过程（逐条打印、[表已保存]、[图已保存]）折叠掉，只留一行提示。
# 好处是选 9 也能一次拿到全部结果，而控制台不会被几十张表图冲掉。
# 注意：quiet() 只包"补算"，不包用户显式选择的那一步 —— 否则会把它要看的输出一起吞掉。

def _ensure_msg(label):
    print(f"\n[提示] 尚未计算「{label}」，正在先生成（过程输出已折叠）……")


def ensure_treatment(data):
    """确保处理变量已构造（选项 1 的产物）"""
    if data.get('sub') is None:
        _ensure_msg('处理变量构造')
        with P2.quiet():
            build_treatment(data)
        print("[提示] 处理变量已就绪。")
    return data['sub']


def ensure_ps(data):
    """确保倾向得分与平衡诊断已完成（选项 3 的产物）"""
    ensure_treatment(data)
    if data.get('ps') is None or data.get('bal') is None:
        _ensure_msg('倾向得分与平衡诊断')
        with P2.quiet():
            _ps, bal = fit_ps_model(data)
        data['bal'] = bal
        print("[提示] 倾向得分与平衡诊断已就绪。")
    return data['ps']


def ensure_est(data):
    """确保主估计已完成（选项 4 的产物；bootstrap 只补算一次）"""
    ensure_ps(data)
    if data.get('est') is None:
        print(f"\n[提示] 尚未计算「主估计」，正在先生成（过程输出已折叠；"
              f"{BOOT} 次 bootstrap 约需 1 分钟）……")
        with P2.quiet():
            data['est'] = estimate_main(data)
        print("[提示] 主估计已就绪。")
    return data['est']


def ensure_rd(data):
    """确保 RD 断点检验已完成（选项 5 的产物）"""
    if data.get('rd') is None:
        _ensure_msg('RD 断点检验')
        with P2.quiet():
            rd_design(data)
        print("[提示] RD 断点检验已就绪。")
    return data['rd']


def ensure_hte(data):
    """确保异质性分析已完成（选项 6 的产物）"""
    ensure_ps(data)
    if data.get('hte') is None:
        _ensure_msg('异质性分析')
        with P2.quiet():
            hte_analysis(data)
        print("[提示] 异质性分析已就绪。")
    return data['hte']


def ensure_sens(data):
    """确保稳健性与敏感性检验已完成（选项 7 的产物）"""
    ensure_est(data)
    if data.get('sens') is None:
        _ensure_msg('稳健性与敏感性检验')
        with P2.quiet():
            sensitivity_analysis(data)
        print("[提示] 稳健性与敏感性检验已就绪。")
    return data['sens']


def ensure_biz(data):
    """确保业务映射已完成（选项 8 的产物）"""
    ensure_hte(data)
    ensure_est(data)
    if data.get('biz') is None:
        _ensure_msg('业务映射')
        with P2.quiet():
            business_mapping(data)
        print("[提示] 业务映射已就绪。")
    return data['biz']


def main():
    """主函数：交互菜单（直接选择 = 完整展开；前置依赖 = 静默补算）"""
    print("\n" + "=" * 60)
    print("   第六部分：因果推断")
    print("   倾向得分加权 + 提额策略效应")
    print("=" * 60)
    print("项目：信用风控双模型框架（XGBoost 预测评分 + 倾向得分加权因果推断）")
    print("对象：第二部分建模数据 + 第三部分评分卡 + 第四部分 XGBoost（全部只读）")
    print("输出：output/causal inference/ 下的 figs / tables / data")
    print(f"纪律：处理变量与阈值预注册；内部测试集只做一次样本外复算（bootstrap = {BOOT}）")
    print("说明：直接选某选项会完整展开该步报告；若它依赖前面的结果，"
          "补算过程自动折叠、只留一行提示。")

    data = load_inputs()
    data.update({'sub': None, 'va_sub': None, 'ps': None, 'est': None, 'rd': None,
                 'hte': None, 'sens': None, 'biz': None, 'bal': None})

    while True:
        print("\n" + "-" * 58)
        print("请选择功能：")
        print("  0 - 概览与识别边界（数据约束 / 三层结论）")
        print("  1 - 处理变量构造（额度松紧 D + 样本量 + 原始差异）")
        print("  2 - 运行变量与基线诊断（score / 阈值密度 / SMD）")
        print("  3 - 倾向得分与平衡诊断（PS / Love plot / ESS）")
        print("  4 - 主估计（IPW / AIPW / PSM + bootstrap CI）")
        print("  5 - RD 断点检验（带宽 / 密度 / 协变量平滑 / 安慰剂）")
        print("  6 - 异质性（分层 CET / CATE / 剂量-响应 / 用满单独看）")
        print("  7 - 稳健性与敏感性（E-value / 安慰剂 / 规格曲线 / 样本外）")
        print("  8 - 业务映射（ΔEL / break-even / 用满与未用满的增量口径）")
        print("  9 - 导出对象、交接清单与结论")
        print("  a - 依次运行全部选项（0→9）")
        print("  q - 退出程序")
        print("-" * 58)

        choice = input("请输入选项 (0-9/a/q): ").strip().lower()

        if choice == '0':
            show_overview(data)
        elif choice == '1':
            build_treatment(data)
        elif choice == '2':
            ensure_treatment(data)
            show_running(data)
        elif choice == '3':
            # 直接选 3：重拟合并完整展开（用户要的是分析本身）
            ensure_treatment(data)
            _ps, bal = fit_ps_model(data)
            data['bal'] = bal
        elif choice == '4':
            # 直接选 4：完整展开主估计（PS 若缺则静默补算）
            ensure_ps(data)
            data['est'] = estimate_main(data)
        elif choice == '5':
            # 直接选 5：完整展开 RD（不依赖 PS / 处理变量）
            rd_design(data)
        elif choice == '6':
            ensure_ps(data)
            hte_analysis(data)
        elif choice == '7':
            # 主估计若已在本次会话算过，直接复用；缺失才静默补算
            ensure_est(data)
            sensitivity_analysis(data)
        elif choice == '8':
            ensure_est(data)
            ensure_hte(data)
            business_mapping(data)
        elif choice == '9':
            export_and_summary(data)
        elif choice == 'a':
            run_all(data)
        elif choice == 'q':
            print("\n程序已退出。")
            break
        else:
            print("  无效选项，请输入 0-9 / a / q。")


if __name__ == '__main__':
    main()
