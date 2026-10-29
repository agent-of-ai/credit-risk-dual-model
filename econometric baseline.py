"""
第三部分：计量经济学基线 —— OLS + WOE/IV + 逻辑回归评分卡
信用风控双模型框架（XGBoost 预测评分 + 倾向得分加权因果推断）

业务定位：
  第二部分已完成数据地基建设（清洗规则、IV 粗筛、7:3 分层划分）。
  本部分在带标签的建模训练集上建立"可解释的计量经济学基线"，
  为后续所有模型的结论比对提供参照系：
    ① OLS 线性概率模型 —— 回答"变量对违约概率的边际效应方向与显著性"，
       是所有解释性结论的锚点；
    ② WOE 最优分箱 + IV —— 把非线性、极端值、缺失吸收到单变量层面，
       得到稳定且业务可读的风险分级；
    ③ 逻辑回归评分卡 —— 在 WoE 输入上做 PD 校准与分数刻度，
       产出可直接上线的评分卡（A/B/PDO），并为第八部分阈值决策提供依据；
    ④ 缺失策略与激励相容性 —— 检验"缺失与违约负相关"是风险规律还是选择效应，
       并切断"故意不填字段以获取更高通过率"的博弈路径（选项 10，本项目的方法论贡献）。

上游衔接（第二部分，exploratory analysis.py）：
  · 数据：output/exploratory analysis/data/credit_train_model.csv（105,000 建模训练集，拟合与调参）
          output/exploratory analysis/data/credit_valid_model.csv（45,000 内部测试集，只做一次性评估）
          output/exploratory analysis/data/credit_test_clean.csv （101,503 无标签，仅预测输出）
  · 复用第二部分的工具函数（_freq_edges / _iv_strength / compute_psi / VAR_CN 等），
    避免清洗与分箱规则在多处重复定义导致口径漂移。

输出布局（一级目录 = 脚本名，二级目录按类型）：
  · output/econometric baseline/figs/    p3_fig01 ~ p3_fig09
  · output/econometric baseline/tables/  全部表格（table_*.csv / scorecard_table.csv）
  · output/econometric baseline/data/    scorecard_objects.pkl 与预测结果

下游衔接：
  · 第四部分 XGBoost：与本部分共享同一训练/验证划分，KS/AUC 可直接对比；
  · 第五部分 SHAP/ALE：以本部分 OLS 系数方向作为"效应方向基准"，
    与 XGBoost 不一致时由 ALE 做第三方仲裁；
  · 第八部分决策流：使用本部分的评分卡刻度表与 KS 最优切点。

本文件流程（交互菜单）：
  0  数据加载与建模数据集概览（划分 / 变量清单 / 角色说明）
  1  最优分箱（ChiMerge 卡方合并 + 单调性约束，固化切点）
  2  正式 WoE 与 IV 复核（分箱明细 / 单调性 / 稀疏箱检查）
  3  多重共线性检验（VIF：原始尺度 + WoE 尺度）
  4  OLS 基线回归（线性概率模型 / 对数模型 / 结构标志位增量模型）
  5  逻辑回归评分卡（WoE 输入，系数显著性与符号校验）
  6  评分卡刻度（A/B/PDO）与分数分布
  7  内部测试集一次性评估（AUC / KS / Lift / 校准 / PSI）
  8  导出评分卡对象与预测结果
  9  完整结论摘要
 10  缺失策略与博弈审计（选择效应 / 博弈暴露 / 政策对比 / 监控建议）

工具库：pandas、numpy、scipy、statsmodels（matplotlib 惰性加载；sklearn.metrics 仅用于 AUC）
"""

import os
import copy
import io
import pickle
import importlib.util
import inspect
import contextlib
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import jarque_bera
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings('ignore')

# ─────────────────── 全局配置 ───────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

# ── 输出目录布局 ──
# 一级目录 = 本脚本的文件名；二级目录按产物类型分为 图像 / 表格 / 数据。
#   图像 → figs/    表格 → tables/    评分卡对象与预测结果 → data/
# 三个建模数据集由第二部分导出，本部分从第二部分的 data/ 只读消费（见 load_data）。
SCRIPT_NAME = 'econometric baseline'
SCRIPT_OUT_DIR = os.path.join(OUTPUT_DIR, SCRIPT_NAME)
FIGURE_DIR = os.path.join(SCRIPT_OUT_DIR, 'figs')      # 图像
TABLE_DIR = os.path.join(SCRIPT_OUT_DIR, 'tables')     # 表格
DATA_DIR = os.path.join(SCRIPT_OUT_DIR, 'data')        # pkl 对象与预测结果

TRAIN_MODEL_FILE = 'credit_train_model.csv'    # 70% 建模训练集（第二部分选项 8 导出）
VALID_MODEL_FILE = 'credit_valid_model.csv'    # 30% 内部测试集（带标签，只做一次性评估）
TEST_CLEAN_FILE = 'credit_test_clean.csv'      # cs-test 清洗版（无标签，仅预测输出）

SAVE_FIGURES = True
SAVE_TABLES = True      # 评分卡表 / WoE 映射 / 系数表是报告与上线交付物，默认落盘
SAVE_DPI = 120
ALPHA = 0.05            # 显著性水平
FIG_PREFIX = 'p3_'      # 图名前缀，避免与第二部分 fig01~fig09 冲突

# ── 分箱参数（评分卡行业惯例）──
PRE_BINS = 20           # ChiMerge 的初始细分箱数
MAX_BINS = 5            # 最终箱数上限（3~5 箱最利于解释与跨期稳定）
MIN_BIN_PCT = 0.05      # 每箱最小样本占比（低于此值 WoE 估计不稳定）
CHI_P = 0.05            # 相邻箱卡方检验显著性水平（不显著 → 合并）
MONOTONIC = True        # 是否强制违约率随箱序单调
CAT_THRESHOLD = 20      # 取值种类 ≤ 此值 → 按实际取值分箱（零膨胀计数变量常用）
NA_BIN_LABEL = '缺失'    # 缺失单独成箱（本数据集收入缺失为 MNAR，不应被填充掩盖）

# ── 缺失处理政策（2026-10-05 新增：应对"反向选择 + 博弈激励"）──
# 为什么需要一层显式政策，而不是直接采用拟合出来的缺失箱 WoE：
#   ① 缺失组违约率更低这件事，控制可观测混杂后净效应归零
#      （OR 0.977, p=0.47；倾向得分匹配后 −0.13pp，95%CI 跨 0）；
#   ② 在高风险层符号直接翻正（年龄<35 +3.32pp、额度使用率 Q4 +1.12pp、有逾期 +2.35pp），
#      说明"缺失更安全"是选择效应而非风险规律，换一批客群就会失效；
#   ③ 更关键：缺失一旦可由申请人选择，观测 WoE 会给"故意不填"发放正分
#      （收入 +2.33 分、受抚养人 +2.74 分），形成激励不相容 ——
#      理性隐藏下 1,276 人靠留空越线，其真实违约率是通过组的 3.73 倍，
#      而 AUC/KS/PSI 全部不报警。
# 因此对"可由申请人控制"的字段施加保守政策（明细见选项 10 的审计）：
#   'observed' 保持观测 WoE            —— 仅用于研究对照，不可上线
#   'neutral'  WoE_缺失 := min(0, WoE) —— 不奖励也不惩罚（ΔAUC ≈ −0.0001）
#   'worst'    WoE_缺失 := 该变量最差档 —— 按最差档计分（ΔAUC ≈ −0.0007，本项目采用）
# 政策在 logit 拟合之前生效，保证分值表 / PD / 评估 / 导出的 pkl 全链路一致。
MISSING_POLICY = 'worst'
MISSING_POLICY_VARS = ['MonthlyIncome', 'NumberOfDependents']   # 仅对自报字段生效
MISSING_POLICY_CHOICES = ['observed', 'neutral', 'worst']       # 审计对比用的候选政策
MISSING_AUDIT_COVARS = ['age', 'ru_l', 'l30', 'l60', 'l90', 'open_lines', 're_lines',
                        'late_special_flag']                     # 选择性检验的控制变量集
PSM_CALIPER_SD = 0.2    # 倾向得分匹配卡钳（logit 尺度的标准差倍数）

# ── 评分卡刻度参数 ──
SCORE_BASE = 600             # 基准分
SCORE_BASE_ODDS_BAD = 1 / 20  # 基准分对应的坏好比（20 个好客户 : 1 个坏客户）
SCORE_PDO = 20               # 好坏比翻倍对应增加的分数（Points to Double the Odds）
# 刻度公式：score = A − B·ln(坏好比)，B = PDO / ln2，A = 基准分 + B·ln(基准坏好比)
# 由于 ln(基准坏好比) = ln(0.05) < 0，故 A ≈ 600 − 86.44 = 513.56；
# 校验：score = 600 时 ln(坏好比) = (A − 600)/B = −2.9957 → 坏好比 = 0.05 → PD = 4.76% ✓
#       score 每 +20 分，坏好比减半（PD 相应下降）

# ── 变量角色 ──
# OLS 不能容忍 NaN：线性路线使用第二部分导出的中位数填充列
OLS_BASE_COLS = [
    'RevolvingUtilizationOfUnsecuredLines', 'age', 'DebtRatio', 'MonthlyIncome_fill',
    'NumberOfTime30-59DaysPastDueNotWorse', 'NumberOfTime60-89DaysPastDueNotWorse',
    'NumberOfTimes90DaysLate', 'NumberOfOpenCreditLinesAndLoans',
    'NumberRealEstateLoansOrLines', 'NumberOfDependents_fill',
]
# 右偏严重、取对数后更接近线性关系的变量（对数模型用）
LOG_TRANSFORM = {
    'RevolvingUtilizationOfUnsecuredLines': 'log1p',
    'DebtRatio': 'log1p',
    'MonthlyIncome_fill': 'log1p',
    'NumberOfDependents_fill': 'log1p',
}
# 结构标志位：检验"异常/缺失"本身是否携带超出清洗后取值的增量风险信息
STRUCT_FLAGS = ['late_special_flag', 'RU_over_limit_flag', 'DebtRatio_unreliable_flag',
                'Income_isna_flag', 'Income_is_zero_flag', 'Dependents_isna_flag',
                'age_isna_flag']
# 定义性共线、线性模型中不可单独识别的标志位：
#   late_special_flag = 1 的行，其三个逾期次数恰好被截断为 96，
#   因此它与线性逾期项近似确定性共线，强行入模会产生量级荒谬的系数
#   （实测约 -23.7，远超概率的取值范围）。该项信息已由"次数=96"这一取值承载，
#   若要单独识别，须改用第 M3 的序数等级规范（见 run_ols）。
FLAG_EXCLUDE = ['late_special_flag']
FLAG_MIN_FREQ = 0.001   # 频率低于 0.1% 的标志位不进入回归（估计不稳定）
# 先验效应方向（+1 表示提高违约概率；0 表示不设先验，做双边检验）
EXPECTED_SIGN = {
    'RevolvingUtilizationOfUnsecuredLines': +1,
    'age': -1,
    'DebtRatio': +1,
    'MonthlyIncome_fill': -1,
    'NumberOfTime30-59DaysPastDueNotWorse': +1,
    'NumberOfTime60-89DaysPastDueNotWorse': +1,
    'NumberOfTimes90DaysLate': +1,
    'NumberOfOpenCreditLinesAndLoans': 0,
    'NumberRealEstateLoansOrLines': 0,
    'NumberOfDependents_fill': +1,
    'late_severity': +1,          # 最严重逾期等级（M4 中替代三个逾期次数变量）
}

# 系数表中派生的中文名（VAR_CN 未覆盖的列）
VAR_CN_EXTRA = {
    'MonthlyIncome_fill': '月收入(填充)',
    'NumberOfDependents_fill': '受抚养人数(填充)',
    'late_special_flag': '逾期特殊编码(96/98)',
    'RU_over_limit_flag': '额度使用率越界',
    'DebtRatio_unreliable_flag': '负债率不可靠',
    'Income_isna_flag': '收入缺失',
    'Income_is_zero_flag': '收入为0',
    'Dependents_isna_flag': '受抚养人数缺失',
    'age_isna_flag': '年龄异常',
    'late_severity': '最严重逾期等级',
}


def _cn(name):
    """取变量的中文名（优先 VAR_CN，其次派生列映射）"""
    return VAR_CN.get(name, VAR_CN_EXTRA.get(name, name))


# ─────────────────── 复用第二部分（上游）工具函数 ───────────────────

def _load_part2():
    """
    加载第二部分脚本并复用其工具函数。

    文件名含空格（exploratory analysis.py），无法用常规 import 语句，
    因此使用 importlib 按路径加载；模块级只有常量与函数定义，不会触发交互菜单。
    """
    path = os.path.join(BASE_DIR, 'exploratory analysis.py')
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"未找到第二部分脚本：{path}\n"
            "第三部分复用其分箱切点/IV/PSI 工具函数，请保持两个脚本位于同一目录。")
    spec = importlib.util.spec_from_file_location('credit_risk_part2', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P2 = _load_part2()

# 版本契约：本部分靠第二部分的 _finish_figure(..., out_dir=) 把图写进自己的 figs/。
# 两个脚本必须同步更新（勿与备份里的旧版本混用），这里提前给出可读报错，
# 而不是等到第一次出图时才抛 TypeError。
if 'out_dir' not in inspect.signature(P2._finish_figure).parameters:
    raise RuntimeError(
        "第二部分脚本版本过旧：exploratory analysis.py 的 _finish_figure 不支持 out_dir 参数。\n"
        "第三部分需要把图写入 output/econometric baseline/figs/，"
        "请改用配套的最新版 exploratory analysis.py（两个脚本需同步更新）。")

# 本部分还需要上游的惰性 pyplot 代理（这样"调用上游"不会加载 matplotlib）
for _need in ['_hr', '_finish_figure', '_get_plt', '_LazyPyplot', 'quiet', 'compute_psi',
              'VAR_CN', 'TARGET', 'ID_COL', 'DATA_DIR']:
    if not hasattr(P2, _need):
        raise RuntimeError(
            f"第二部分脚本版本不匹配：缺少 {_need}（三个脚本需同步更新，勿与旧备份混用）。")

_hr = P2._hr
VAR_CN = P2.VAR_CN
TARGET = P2.TARGET
ID_COL = P2.ID_COL
FEATURE_COLS = list(P2.FEATURE_COLS)
CONTINUOUS_COLS = list(P2.CONTINUOUS_COLS)
COUNT_COLS = list(P2.COUNT_COLS)
LATE_COLS = list(P2.LATE_COLS)

# 三个建模数据集由第二部分导出，因此按"产出者"归口到第二部分的 data/ 目录读取。
# 这里不复制路径常量，而是复用 P2.DATA_DIR，保证目录改名只需改一处。
PART2_DATA_DIR = getattr(P2, 'DATA_DIR', OUTPUT_DIR)

# ── matplotlib 惰性加载 ──
# 本部分（下游）不再直接 import matplotlib：复用上游的惰性代理，只有真正出图时才触发导入。
# 因此只跑表格类选项时，整个过程不会加载绘图库；中文字体设置仍由上游统一负责。
plt = P2._LazyPyplot()


def _finish_figure(fig, filename):
    """
    图统一收尾：复用第二部分的实现（字体、DPI、plt.show 逻辑一致），
    但把图写进**本部分自己的** figs/ 目录，避免与第二部分的 fig01~fig09 混放。
    注意 SAVE_FIGURES / SAVE_DPI 仍由图函数所在模块（第二部分）的配置决定。
    """
    return P2._finish_figure(fig, filename, out_dir=FIGURE_DIR)


# ─────────────────── 通用工具函数 ───────────────────

def _ensure_dirs(sub=None):
    """确保输出目录存在（figs / tables / data 三个二级目录随用随建）"""
    for d in ([sub] if sub else [FIGURE_DIR, TABLE_DIR, DATA_DIR]):
        os.makedirs(d, exist_ok=True)


def _save_table(df_table, filename):
    """关键表格落盘（CSV，UTF-8-SIG 保证 Excel 中文不乱码）"""
    if SAVE_TABLES:
        _ensure_dirs(TABLE_DIR)
        path = os.path.join(TABLE_DIR, filename)
        df_table.to_csv(path, encoding='utf-8-sig')
        print(f"  [表已保存] {path}")


def _save_pickle(obj, filename):
    """固化对象（WoE 映射表 / 模型参数），供第四、五、八部分复用"""
    _ensure_dirs(DATA_DIR)
    path = os.path.join(DATA_DIR, filename)
    with open(path, 'wb') as f:
        pickle.dump(obj, f)
    print(f"  [对象已保存] {path}")
    return path


def _fmt_edge(v):
    """分箱边界格式化（用于生成可读的区间标签）"""
    if np.isneginf(v):
        return '-inf'
    if np.isposinf(v):
        return '+inf'
    v = float(v)
    return f'{v:,.4f}'.rstrip('0').rstrip('.') if abs(v) < 1e6 else f'{v:.4g}'


def _pct(x, digits=3):
    """百分比格式化"""
    return f'{x * 100:.{digits}f}%'


def _stars(p):
    """显著性星号标记（经济学论文惯例）"""
    if p != p:
        return ''
    if p < 0.01:
        return '***'
    if p < 0.05:
        return '**'
    if p < 0.1:
        return '*'
    return ''


# ─────────────────── 数据加载 ───────────────────

def _model_file(filename):
    """
    定位第二部分导出的建模数据集：优先取第二部分自己的 data/ 目录，
    若不存在则回退到 output/ 根目录（兼容旧布局），便于迁移期不中断。
    """
    new = os.path.join(PART2_DATA_DIR, filename)
    if os.path.exists(new):
        return new
    return os.path.join(OUTPUT_DIR, filename)


def load_data(verbose=True):
    """
    加载第二部分导出的三个建模数据集。

    设计要点：第三部分不做任何清洗与划分，只消费第二部分固化好的 CSV，
    保证两个部分使用完全相同的样本与规则（避免规则漂移）。
    文件按"产出者"归口：位于 <output>/exploratory analysis/data/。
    """
    paths = {
        'train': _model_file(TRAIN_MODEL_FILE),
        'valid': _model_file(VALID_MODEL_FILE),
        'test': _model_file(TEST_CLEAN_FILE),
    }
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "未找到第二部分导出的建模数据集，请先运行 exploratory analysis.py 的选项 8。\n"
            f"期望位置：{PART2_DATA_DIR}\n  未找到：\n  " + "\n  ".join(missing))

    df_train = pd.read_csv(paths['train'], index_col=0)
    df_valid = pd.read_csv(paths['valid'], index_col=0)
    df_test = pd.read_csv(paths['test'], index_col=0)

    if verbose:
        print("建模数据集加载成功！")
        print(f"  建模训练集: {TRAIN_MODEL_FILE}  →  {df_train.shape}"
              f"  违约率 {_pct(df_train[TARGET].mean())}")
        print(f"  内部测试集: {VALID_MODEL_FILE}  →  {df_valid.shape}"
              f"  违约率 {_pct(df_valid[TARGET].mean())}")
        print(f"  无标签测试: {TEST_CLEAN_FILE}    →  {df_test.shape}"
              f"  （标签全空，仅用于预测输出）")
        print("  说明：清洗规则与 7:3 分层划分均由第二部分固化，本部分不再改动样本。")
    return df_train, df_valid, df_test


# ─────────────────── 选项 1：最优分箱（ChiMerge + 单调性约束） ───────────────────

def _fine_edges(x, n_pre=PRE_BINS):
    """
    生成初始细分箱的边界数组。

    两条路径：
      ① 取值种类 ≤ CAT_THRESHOLD（如 0/1/2… 的零膨胀计数变量）→ 直接按实际取值切分；
      ② 取值种类多（连续型）→ 复用第二部分 _freq_edges 的"按累计频率在实际取值上切分"。
    返回形如 [-inf, c1, c2, …, +inf] 的边界数组；无法分箱（单一取值）时返回 None。
    """
    s = pd.Series(x).dropna().astype(float)
    if s.nunique() < 2:
        return None
    if s.nunique() > CAT_THRESHOLD:
        edges = P2._freq_edges(s, n_pre)
        if edges is not None and len(edges) >= 3:
            return np.asarray(edges, dtype=float)
    # 按实际取值切分：相邻取值取中点，保证每个取值自成一箱
    vals = np.sort(s.unique())
    mids = (vals[:-1] + vals[1:]) / 2.0
    return np.unique(np.concatenate([[-np.inf], mids, [np.inf]]))


def _bin_index(x, edges):
    """把取值映射为细分箱号（0 起；右开区间 (lo, hi]）"""
    arr = np.asarray(x, dtype=float)
    idx = np.searchsorted(edges, arr, side='left') - 1
    return np.clip(idx, 0, len(edges) - 2).astype(int)


def _chi2_adjacent(bad_i, bad_j, n_i, n_j):
    """
    相邻两箱的卡方统计量（2×2 列联表：好/坏 × 箱 i/箱 j）。

    卡方越大说明两箱的违约率差异越显著，越不应该合并；
    ChiMerge 每轮合并卡方最小的相邻对（差异最不显著的一对）。
    """
    good_i, good_j = n_i - bad_i, n_j - bad_j
    table = np.array([[good_i, bad_i], [good_j, bad_j]], dtype=float)
    if table.sum() == 0 or (table.sum(axis=0) == 0).any() or (table.sum(axis=1) == 0).any():
        return 0.0
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    return float(chi2)


def _pick_merge_pair(n, bad, min_bin_pct, monotonic, total):
    """
    决定本轮合并哪一对相邻箱，返回 (位置, 原因)；无需合并时返回 (None, '')

    优先级（评分卡标准做法）：
      1) 箱数超上限            → 合并卡方最小的一对（信息损失最小）
      2) 存在占比过低的箱      → 把最小的箱与相邻箱合并（选卡方更小的邻居）
      3) 存在违反单调性的相邻对 → 在违反单调的对中合并卡方最小的一对
    """
    n = np.asarray(n, dtype=float)
    bad = np.asarray(bad, dtype=float)
    rate = np.divide(bad, n, out=np.zeros_like(bad), where=n > 0)
    k = len(n)
    if k <= 2:
        return None, ''
    chi = np.array([_chi2_adjacent(bad[i], bad[i + 1], n[i], n[i + 1]) for i in range(k - 1)])

    if k > MAX_BINS:
        return int(np.argmin(chi)), f'箱数 {k} > {MAX_BINS}，合并卡方最小的一对'

    small = np.flatnonzero(n / total < min_bin_pct)
    if len(small) > 0:
        pos = int(small[np.argmin(n[small])])
        cands = [p for p in (pos - 1, pos) if 0 <= p <= k - 2]
        if cands:
            best = min(cands, key=lambda p: chi[p])
            return int(best), f'第 {pos + 1} 箱占比 {_pct(n[pos] / total, 2)} < {_pct(min_bin_pct, 0)}，与相邻箱合并'

    if monotonic and k >= 3:
        overall = np.sign(rate[-1] - rate[0])
        if overall == 0:
            overall = np.sign(stats.spearmanr(np.arange(k), rate)[0]) or 1
        viol = [i for i in range(k - 1) if (rate[i + 1] - rate[i]) * overall < -1e-12]
        if viol:
            best = min(viol, key=lambda p: chi[p])
            return int(best), f'第 {best + 1}~{best + 2} 箱违反单调性，合并卡方最小的一对'
    return None, ''


def _chimerge(edges, x, y, verbose=False):
    """
    ChiMerge 卡方分箱：从细分箱出发，按 _pick_merge_pair 的规则迭代合并，
    直到满足「箱数 ≤ MAX_BINS、每箱占比 ≥ MIN_BIN_PCT、违约率单调」三个约束。

    实现要点：先用 bincount 统计每个细分箱的样本数与违约数（O(N)），
    之后每轮合并只需对连续分组求和（O(箱数)），整体复杂度与样本量线性相关。

    返回: (合并后的边界数组, 合并日志 list)
    """
    idx = _bin_index(x, edges)
    y = np.asarray(y, dtype=float)
    k0 = len(edges) - 1
    fine_n = np.bincount(idx, minlength=k0).astype(float)
    fine_bad = np.bincount(idx, weights=y, minlength=k0)

    ends = list(range(1, k0 + 1))                 # 每组的右端（不含）
    starts = [0] + ends[:-1]                      # 每组的左端
    log = []
    while True:
        n = np.array([fine_n[starts[i]:ends[i]].sum() for i in range(len(ends))])
        bad = np.array([fine_bad[starts[i]:ends[i]].sum() for i in range(len(ends))])
        pos, why = _pick_merge_pair(n, bad, MIN_BIN_PCT, MONOTONIC, n.sum())
        if pos is None:
            break
        if verbose:
            log.append(why)
        ends[pos] = ends[pos + 1]                 # 合并第 pos 与 pos+1 组
        del ends[pos + 1]
        del starts[pos + 1]
        if len(ends) <= 2:
            break
    merged_edges = np.array([edges[s] for s in starts] + [edges[-1]], dtype=float)
    return merged_edges, log


def fit_bin_spec(x, y, verbose=False):
    """
    单变量最优分箱：返回分箱规格 spec（可直接 pickle 固化）

    spec = {
      'edges'      : 边界数组（长度 = 箱数 + 1），缺失箱不在其中
      'n_groups'   : 有值箱的箱数
      'labels'     : {箱号: 可读区间标签}，缺失箱的箱号 = n_groups
      'has_na'     : 是否存在缺失样本
      'n_na'       : 缺失样本数
      'mono_rho'   : 违约率对箱序的 Spearman ρ（单调性度量）
      'merge_log'  : 合并过程说明
      'type'       : 'numeric'
    }

    缺失处理：本数据集的两个缺失变量均通过卡方检验确认与违约显著相关（非随机缺失），
    但方向与直觉相反 —— 缺失组违约率反而更低：
      · MonthlyIncome : 缺失 20,857 条，缺失组 5.50% vs 完整组 6.98%（chi²=57.8, p<1e-13）
      · NumberOfDependents: 缺失 2,740 条，缺失组 4.67% vs 完整组 6.74%（chi²=17.9, p<1e-5）
    原因是缺失者画像明显更"轻"：额度使用率中位数 0.08（完整组 0.18）、
    年龄中位数 57（51）、信贷账户数 6（8），多为低活跃或退休客群。
    因此缺失本身携带方向明确的风险信号，必须**单独成箱**由 WoE 承载，
    而不是用中位数填充把这一信号抹平。
    """
    x = pd.Series(np.asarray(x), dtype=float)
    y = pd.Series(np.asarray(y), dtype=float)
    na_mask = x.isna()
    x_ok, y_ok = x[~na_mask], y[~na_mask]

    edges = _fine_edges(x_ok)
    if edges is None or len(edges) < 3:
        return None
    merged_edges, log = _chimerge(edges, x_ok.values, y_ok.values, verbose=verbose)

    n_groups = len(merged_edges) - 1
    labels = {}
    for c in range(n_groups):
        labels[c] = f'({_fmt_edge(merged_edges[c])}, {_fmt_edge(merged_edges[c + 1])}]'
    has_na = bool(na_mask.any())
    if has_na:
        labels[n_groups] = NA_BIN_LABEL

    codes = _bin_codes(x, merged_edges, n_groups)
    stat = _bin_stats(codes, y, n_groups + (1 if has_na else 0))
    rates = stat['违约率'].values[:n_groups]
    mono_rho = (float(stats.spearmanr(np.arange(n_groups), rates)[0])
                if n_groups >= 3 and np.std(rates) > 0 else np.nan)

    return {
        'edges': merged_edges,
        'n_groups': n_groups,
        'labels': labels,
        'has_na': has_na,
        'n_na': int(na_mask.sum()),
        'mono_rho': mono_rho,
        'merge_log': log,
        'type': 'numeric',
    }


def _bin_codes(x, edges, n_groups):
    """按边界数组把序列映射为箱号；缺失记为 n_groups（专用缺失箱）"""
    arr = np.asarray(x, dtype=float)
    idx = np.searchsorted(edges, arr, side='left') - 1
    idx = np.clip(idx, 0, n_groups - 1)
    idx = np.where(np.isnan(arr), n_groups, idx)
    return idx.astype(int)


def _apply_bin_spec(x, spec):
    """把已固化的分箱规格应用到新数据（测试集 / 新申请件），返回箱号数组"""
    return _bin_codes(x, spec['edges'], spec['n_groups'])


def _bin_stats(codes, y, n_total_groups):
    """按箱号统计样本数 / 违约数 / 违约率"""
    d = pd.DataFrame({'code': np.asarray(codes), 'y': np.asarray(y, dtype=float)})
    g = d.groupby('code')['y'].agg(['count', 'sum']).reindex(range(n_total_groups))
    g = g.fillna(0.0)
    out = pd.DataFrame({
        '箱号': g.index.astype(int),
        '样本数': g['count'].astype(int).values,
        '违约数': g['sum'].astype(int).values,
    })
    out['违约率'] = out['违约数'] / out['样本数'].replace(0, np.nan)
    out['样本占比'] = out['样本数'] / out['样本数'].sum()
    return out


def _woe_iv_from_codes(codes, y, spec, smooth='laplace'):
    """
    在**已固化分箱**上计算正式 WoE / IV。

    WoE_i = ln( 好客户占比_i / 坏客户占比_i )
    IV    = Σ (好客户占比_i − 坏客户占比_i) · WoE_i

    平滑策略与第二部分保持一致（默认 Laplace 加 1 伪计数）：
    分箱阶段已通过 ChiMerge 合并零违约箱，因此平滑对结果影响极小，
    保留它只是为了让"零好客户箱"这类边界情形也不会让 WoE 爆掉。
    """
    stat = _bin_stats(codes, y, spec['n_groups'] + (1 if spec['has_na'] else 0))
    stat = stat[stat['样本数'] > 0].reset_index(drop=True)
    if stat.empty:
        return None, np.nan
    n_bad = stat['违约数'].sum()
    n_good = stat['样本数'].sum() - n_bad
    if n_bad == 0 or n_good == 0:
        return None, np.nan

    if smooth == 'laplace':
        bad_s = stat['违约数'] + 1.0
        good_s = (stat['样本数'] - stat['违约数']) + 1.0
        dist_bad = bad_s / bad_s.sum()
        dist_good = good_s / good_s.sum()
    else:
        dist_bad = stat['违约数'] / n_bad
        dist_good = (stat['样本数'] - stat['违约数']) / n_good

    stat['分箱'] = [spec['labels'].get(int(c), str(c)) for c in stat['箱号']]
    stat['好客户占比'] = dist_good.values
    stat['坏客户占比'] = dist_bad.values
    stat['WoE'] = np.log(dist_good.values / dist_bad.values)
    stat['IV贡献'] = (dist_good.values - dist_bad.values) * stat['WoE'].values
    stat['累计IV'] = stat['IV贡献'].cumsum()
    stat['箱内违约率'] = stat['违约率']
    iv_total = float(stat['IV贡献'].sum())
    return stat, iv_total


def _fit_woe_map(df, verbose=True):
    """
    对全部候选变量做最优分箱并计算 WoE，产出可固化的 WoE 映射表。

    返回 woe_map = {变量: spec}，spec 中新增 'woe'（{箱号: WoE}）、'iv'、'iv_strength'。
    """
    if verbose:
        _hr("最优分箱：ChiMerge 卡方合并 + 单调性约束")
        print(f"""
  参数：初始细分箱 {PRE_BINS} 箱 → 合并至最多 {MAX_BINS} 箱；
        每箱样本占比 ≥ {_pct(MIN_BIN_PCT, 0)}；相邻箱卡方 p ≥ {CHI_P} 时合并；
        违约率要求单调（{'是' if MONOTONIC else '否'}）；缺失单独成一箱。

  ── 为什么用 ChiMerge 而不是直接等频 10 箱 ──
    等频箱只保证样本量均衡，不保证"箱间违约率差异显著"，也不保证单调；
    评分卡要求每个箱的区分是统计上站得住的、且风险随箱序单调，
    否则业务方无法解释、跨期也不稳定。ChiMerge 用卡方检验逐轮合并
    差异最不显著的相邻箱，是在"信息量"与"稳定性/可解释性"之间取平衡。
""")
    y = df[TARGET]
    woe_map = {}
    rows = []
    for c in FEATURE_COLS:
        spec = fit_bin_spec(df[c], y, verbose=False)
        if spec is None:
            print(f"  ⚠ {VAR_CN[c]}：取值唯一，无法分箱，跳过")
            continue
        tab, iv = _woe_iv_from_codes(_apply_bin_spec(df[c], spec), y, spec)
        if tab is None:
            print(f"  ⚠ {VAR_CN[c]}：分箱后无法计算 WoE，跳过")
            continue
        spec['woe'] = {int(r['箱号']): float(r['WoE']) for _, r in tab.iterrows()}
        spec['iv'] = iv
        spec['iv_strength'] = P2._iv_strength(iv)
        spec['bin_table'] = tab
        woe_map[c] = spec

        rates = tab.loc[tab['箱号'] < spec['n_groups'], '违约率'].values
        if spec['n_groups'] == 2:
            mono = '两箱（必然单调）'
        elif spec['mono_rho'] != spec['mono_rho']:
            mono = '非单调'
        elif abs(spec['mono_rho']) >= 0.8:
            mono = '单调'
        elif abs(spec['mono_rho']) >= 0.5:
            mono = '弱单调'
        else:
            mono = '非单调'
        rows.append({
            '变量': c,
            '中文名': VAR_CN[c],
            '箱数': spec['n_groups'],
            '缺失箱': '有' if spec['has_na'] else '无',
            'IV': round(iv, 4),
            'IV强度': spec['iv_strength'],
            '单调性ρ': round(spec['mono_rho'], 3) if spec['mono_rho'] == spec['mono_rho'] else np.nan,
            '趋势': mono,
            '首箱违约率%': round(rates[0] * 100, 3) if len(rates) else np.nan,
            '末箱违约率%': round(rates[-1] * 100, 3) if len(rates) else np.nan,
        })
    summary = pd.DataFrame(rows).sort_values('IV', ascending=False).reset_index(drop=True)
    summary.insert(0, 'IV排名', np.arange(1, len(summary) + 1))
    if verbose:
        print(summary.to_string(index=False))
        n_na_bins = int(summary['缺失箱'].eq('有').sum())
        print(f"""
  ── 分箱结果说明 ──
    · 共 {len(summary)} 个变量完成最优分箱，其中 {n_na_bins} 个变量带独立缺失箱。
      MonthlyIncome / NumberOfDependents 的缺失经卡方检验与违约显著相关（非随机缺失），
      且缺失组违约率**反而更低**（5.50% vs 6.98%；4.67% vs 6.74%）——
      缺失者画像更轻（额度使用率低、年龄大、账户少）。
      保留缺失箱可让 WoE 直接承载这一方向信号，优于中位数填充。
    · 与第二部分等频 10 箱的 IV 粗筛相比，本表的 IV 更小、更"保守"，
      这是箱数减少（信息被合并）的正常结果，也是评分卡需要的稳定口径。
    · 单调性不足的变量在评分卡中仍可使用，但需在报告中说明其非单调含义
      （通常出现在零膨胀计数变量上：0 次与 1~2 次逾期的风险差异并非线性）。
""")
    return woe_map, summary


def apply_missing_policy(woe_map, policy=None, policy_vars=None, verbose=False):
    """
    对指定变量施加缺失处理政策（在 logit 拟合之前执行，全链路一致）。

    只改写"缺失箱"的 WoE，不动分箱边界、也不动其它箱：
      · 'observed'：保持数据拟合出来的缺失箱 WoE（可复现审计中的"现状"对照）
      · 'neutral' ：WoE_缺失 := min(0, WoE_缺失)
                    WoE = 0 表示该箱坏好比与整体基准持平 → 缺失既不加分也不扣分
      · 'worst'   ：WoE_缺失 := min(该变量所有非缺失箱的 WoE)
                    即"不填按最差档处理"，是风控行业通行的一致性规则

    返回: (施加政策后的 woe_map 深拷贝, 政策影响明细 DataFrame)
    原始值一律保留在 spec['woe_observed'] 中，供选项 10 的审计与报告比对。
    """
    policy = policy or MISSING_POLICY
    policy_vars = MISSING_POLICY_VARS if policy_vars is None else policy_vars
    if policy not in MISSING_POLICY_CHOICES:
        raise ValueError(f"未知的缺失政策 {policy}，可选 {MISSING_POLICY_CHOICES}")

    wm = copy.deepcopy(woe_map)
    rows = []
    for c, spec in wm.items():
        spec.setdefault('woe_observed', dict(spec['woe']))
        spec['na_policy'] = 'observed'
        if not spec.get('has_na'):
            continue
        na_code = spec['n_groups']
        woe_na = float(spec['woe_observed'][na_code])
        peers = [float(spec['woe_observed'][k]) for k in range(spec['n_groups'])]
        applied = c in policy_vars and policy != 'observed'
        if applied and policy == 'neutral':
            new_woe = min(0.0, woe_na)
        elif applied and policy == 'worst':
            new_woe = min(peers)
        else:
            new_woe = woe_na
        spec['woe'][na_code] = new_woe
        spec['na_policy'] = policy if applied else 'observed'
        spec['woe_na_after'] = float(new_woe)
        if applied:
            rows.append({
                '变量': c,
                '中文名': _cn(c),
                '缺失样本数': int(spec['n_na']),
                'WoE(观测)': round(woe_na, 6),
                'WoE(政策后)': round(new_woe, 6),
                'WoE(该变量最差档)': round(min(peers), 6),
                '政策': policy,
                '说明': {'neutral': '缺失 → 中性（不加分不扣分）',
                         'worst': '缺失 → 最差档（不填按最差计）'}[policy],
            })
    detail = pd.DataFrame(rows)
    if verbose:
        _hr(f"缺失处理政策：{policy}")
        if detail.empty:
            print("  没有变量需要施加缺失政策（或政策为 observed）。")
        else:
            print(detail.to_string(index=False))
            print(f"""
  ── 政策说明 ──
    · 只对"可由申请人控制"的字段生效：{', '.join(_cn(v) for v in policy_vars)}；
    · 政策在逻辑回归拟合之前改写缺失箱 WoE，因此分值表、PD、评估、导出的 pkl 自动一致；
    · IV 与分箱边界保持不变（IV 是数据信息量的诊断量，不随政策变化），
      WoE 的原始值保存在 spec['woe_observed'] 中，便于选项 10 做政策对比。
""")
    return wm, detail


# ─────────────────── 选项 0：数据加载与建模数据集概览 ───────────────────

def show_overview(df_train, df_valid, df_test):
    """选项0：确认三份数据集的规模、违约率与变量角色，明确本部分的分析边界"""
    _hr("建模数据集概览（由第二部分选项 8 固化导出）")
    rows = []
    for name, df in [('建模训练集', df_train), ('内部测试集', df_valid), ('无标签测试集', df_test)]:
        y = df[TARGET]
        rows.append({
            '数据集': name,
            '样本数': len(df),
            '违约数': int(y.sum()) if y.notna().all() else np.nan,
            '违约率': _pct(y.mean()) if y.notna().all() else '无标签',
            '用途': {'建模训练集': '拟合 OLS / 评分卡，交叉验证调参',
                     '内部测试集': '最终一次性评估（不参与训练）',
                     '无标签测试集': '仅输出预测（不产生评估结论）'}[name],
        })
    print(pd.DataFrame(rows).to_string(index=False))

    _hr("变量清单与角色")
    role_rows = []
    for c in FEATURE_COLS:
        if c in CONTINUOUS_COLS:
            role = '连续'
        elif c in LATE_COLS:
            role = '计数（逾期次数）'
        else:
            role = '计数'
        role_rows.append({
            '变量': c,
            '中文名': VAR_CN[c],
            '类型': role,
            '训练集缺失': int(df_train[c].isna().sum()),
            'IV粗筛(第二部分)': '',
        })
    role_df = pd.DataFrame(role_rows)
    print(role_df[['变量', '中文名', '类型', '训练集缺失']].to_string(index=False))

    der_cols = ['MonthlyIncome_fill', 'NumberOfDependents_fill'] + STRUCT_FLAGS
    print(f"""
  第二部分另外导出的派生列（本部分按用途区别使用）：
    · 中位数填充列 {', '.join(['MonthlyIncome_fill', 'NumberOfDependents_fill'])}
      → 仅用于 **OLS / 线性路线**（OLS 不能容忍 NaN）；
    · 结构标志位 {', '.join(STRUCT_FLAGS)}
      → 用于检验"异常/缺失本身"是否携带超出清洗后取值的增量信息（选项 4 的 M3）。
    · 评分卡路线（选项 1~2、5~8）使用**原始列 + 独立缺失箱**：
      缺失经检验与违约显著相关且方向明确（缺失组违约率更低），
      独立成箱可保留该信息，比中位数填充更贴近数据生成过程。

  ── 本部分的分析边界 ──
    · 只使用带标签的建模训练集做估计，内部测试集仅用于最终一次性评估；
    · 分箱切点、WoE 映射表、评分卡系数全部在训练集上估计并固化（pickle），
      第四、五、八部分直接复用，禁止在测试集上重新拟合；
    · 本部分不处理 cs-test.csv 的评估问题（其标签为空），只导出预测结果。
""")

#
# ─────────────────── 选项 2：正式 WoE 与 IV 复核 ───────────────────

def show_woe_iv(woe_map, summary, top_n=6):
    """选项2：展示正式 WoE/IV 的分箱明细、单调性与稀疏箱检查"""
    _hr("正式 WoE / IV 汇总（最优分箱后）")
    print(summary.to_string(index=False))

    n_drop = int((summary['IV'] < 0.02).sum())
    if n_drop:
        drop_names = ', '.join(summary.loc[summary['IV'] < 0.02, '中文名'])
        print(f"""
  ⚠ 有 {n_drop} 个变量在最优分箱后 IV < 0.02（{drop_names}）：
    它们在等频 10 箱粗筛时 IV ≥ 0.02，但经过卡方合并与单调性约束后信息被压缩。
    原因通常是关系本身非线性（中间箱风险最高），强约束单调性会把两侧合并掉。
    ⇒ 处理建议：评分卡中剔除（保留 IV ≥ 0.02 的变量）；
      但 OLS 与第四部分 XGBoost 仍保留它们 —— 树模型不需要单调假设，
      可用于检验"评分卡因单调约束损失了多少信息"。
""")

    _hr("分箱明细（IV 排名前 %d 的变量）" % top_n)
    for c in summary['变量'].head(top_n):
        spec = woe_map[c]
        tab = spec['bin_table']
        show = tab[['箱号', '分箱', '样本数', '样本占比', '违约数', '违约率', 'WoE', 'IV贡献', '累计IV']].copy()
        show['样本占比'] = (show['样本占比'] * 100).round(2).astype(str) + '%'
        show['违约率'] = (show['违约率'] * 100).round(3).astype(str) + '%'
        for col in ['WoE', 'IV贡献', '累计IV']:
            show[col] = show[col].round(4)
        _hr(f"{VAR_CN[c]}（IV = {spec['iv']:.4f}，{spec['iv_strength']}，"
            f"{spec['n_groups']} 箱{'，含缺失箱' if spec['has_na'] else ''}）")
        print(show.to_string(index=False))

    _hr("评分卡变量质量检查")
    checks = []
    for c, spec in woe_map.items():
        tab = spec['bin_table']
        n_zero_bad = int((tab['违约数'] == 0).sum())
        n_sparse = int((tab['样本占比'] < MIN_BIN_PCT).sum())
        checks.append({
            '变量': c,
            '中文名': VAR_CN[c],
            '箱数': spec['n_groups'],
            '零违约箱': n_zero_bad,
            '占比<5%的箱': n_sparse,
            'WoE范围': round(float(tab['WoE'].max() - tab['WoE'].min()), 4),
            '单调性ρ': round(spec['mono_rho'], 3) if spec['mono_rho'] == spec['mono_rho'] else np.nan,
            '是否入选评分卡': '是' if spec['iv'] >= 0.02 else '否（IV<0.02）',
        })
    chk_df = pd.DataFrame(checks)
    print(chk_df.to_string(index=False))
    print("""
  ── 检查项含义 ──
    · 零违约箱：必须为 0。WoE 需要好坏客户占比都非零，零违约箱会让 WoE 发散；
    · 占比 < 5% 的箱：应尽量为 0。小箱的 WoE 由少量样本决定，跨期容易翻转；
    · WoE 范围：反映该变量的风险跨度，范围越大区分能力越强；
    · 单调性 ρ：|ρ| ≥ 0.8 视为单调。零膨胀计数变量出现非单调属正常现象
      （0 次逾期与 1~2 次逾期的风险差异不是线性的）。
""")

    # ── 缺失政策（选项 10 会做完整审计，这里先给出政策口径）──
    _hr("缺失处理政策（评分卡实际采用的口径）")
    pol_rows = []
    for c, spec in woe_map.items():
        if not spec.get('has_na'):
            continue
        na_code = spec['n_groups']
        woe_obs = float(spec.get('woe_observed', spec['woe']).get(na_code, np.nan))
        woe_use = float(spec['woe'][na_code])
        pol_rows.append({
            '变量': c, '中文名': _cn(c), '缺失样本数': int(spec['n_na']),
            'WoE(观测)': round(woe_obs, 6), 'WoE(采用)': round(woe_use, 6),
            '政策': spec.get('na_policy', 'observed'),
            '是否被调整': '是' if abs(woe_use - woe_obs) > 1e-9 else '',
        })
    if pol_rows:
        print(pd.DataFrame(pol_rows).to_string(index=False))
    print(f"""
  当前政策：MISSING_POLICY = '{MISSING_POLICY}'
    · 生效字段：{', '.join(_cn(v) for v in MISSING_POLICY_VARS) if MISSING_POLICY != 'observed' else '（无）'}
    · 上表的 bin_table（本选项明细表）展示的是**观测 WoE**（数据原始口径，用于看信号强弱）；
      评分卡实际使用的是 'WoE(采用)' —— 政策只改写缺失箱，其它箱与分箱边界不变；
    · 为什么不用观测值：缺失与违约的负相关控制混杂后归零、在高风险层翻正，
      且"缺失给正分"会被策略性利用（详见选项 10 的完整审计与压力测试）。
""")

    # ── 明细表落盘 ──
    long_rows = []
    for c, spec in woe_map.items():
        t = spec['bin_table'].copy()
        t.insert(0, '变量', c)
        t.insert(1, '中文名', VAR_CN[c])
        t.insert(2, 'IV', round(spec['iv'], 6))
        long_rows.append(t)
    _save_table(pd.concat(long_rows, ignore_index=True), 'table_woe_final.csv')
    _save_table(chk_df, 'table_bin_summary.csv')

    # ── 可视化：Top-N 变量的分箱违约率与 WoE ──
    top_vars = summary['变量'].head(top_n).tolist()
    ncols = 3
    nrows = int(np.ceil(len(top_vars) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.0 * nrows))
    axes = np.atleast_1d(axes).flatten()
    base_rate = None
    for ax, c in zip(axes, top_vars):
        spec = woe_map[c]
        tab = spec['bin_table']
        x = np.arange(len(tab))
        labels = [s if len(s) <= 18 else s[:16] + '…' for s in tab['分箱']]
        bars = ax.bar(x, tab['违约率'] * 100, color='coral', alpha=0.75, edgecolor='black',
                      label='箱内违约率(%)')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=40, ha='right', fontsize=7)
        ax.set_ylabel('违约率 (%)', color='coral')
        ax2 = ax.twinx()
        ax2.plot(x, tab['WoE'], 'o-', color='steelblue', linewidth=2, markersize=6, label='WoE')
        ax2.axhline(0, color='gray', linestyle=':', linewidth=1)
        ax2.set_ylabel('WoE', color='steelblue')
        mono_txt = f"ρ = {spec['mono_rho']:.2f}" if spec['mono_rho'] == spec['mono_rho'] else '两箱'
        ax.set_title(f"{VAR_CN[c]}\nIV = {spec['iv']:.4f}（{spec['iv_strength']}） ｜ {mono_txt}",
                     fontsize=10)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, loc='upper left')
    for ax in axes[len(top_vars):]:
        ax.axis('off')
    plt.suptitle('最优分箱结果：箱内违约率与 WoE（训练集）', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    _finish_figure(fig, f'{FIG_PREFIX}fig01_binning_woe.png')
    return chk_df


def get_scorecard_vars(woe_map, iv_min=0.02):
    """评分卡入选变量：IV ≥ iv_min（默认 0.02，评分卡通用门槛）"""
    return [c for c, spec in woe_map.items() if spec['iv'] >= iv_min]


def _to_woe_frame(df, woe_map, cols=None):
    """把原始数据映射为 WoE 数据框（按固化切点，缺失箱用其 WoE 填充）"""
    cols = list(woe_map.keys()) if cols is None else cols
    out = pd.DataFrame(index=df.index)
    for c in cols:
        spec = woe_map[c]
        codes = _apply_bin_spec(df[c], spec)
        out[c] = [spec['woe'].get(int(k), np.nan) for k in codes]
    return out


# ─────────────────── 选项 3：多重共线性检验（VIF） ───────────────────

def _vif_table(X):
    """计算 VIF（含常数项的对齐处理：VIF 只对解释变量计算）"""
    Xc = sm.add_constant(X.astype(float), has_constant='add')
    rows = []
    for i, c in enumerate(Xc.columns):
        if c == 'const':
            continue
        try:
            v = float(variance_inflation_factor(Xc.values, i))
        except Exception:
            v = np.nan
        rows.append({'变量': c, 'VIF': v})
    out = pd.DataFrame(rows)
    out['判定'] = pd.cut(out['VIF'], bins=[-np.inf, 5, 10, np.inf],
                        labels=['可接受(<5)', '需关注(5~10)', '严重(>10)'])
    out = out.sort_values('VIF', ascending=False).reset_index(drop=True)
    return out


def show_vif(df_train, woe_map):
    """选项3：分别在原始尺度与 WoE 尺度上检验多重共线性"""
    _hr("VIF 检验 —— 原始尺度（OLS 基线使用的变量集）")
    X_raw = _build_design(df_train, use_log=False)
    vif_raw = _vif_table(X_raw)
    print(vif_raw.to_string(index=False))

    _hr("VIF 检验 —— WoE 尺度（评分卡使用的变量集）")
    sc_vars = get_scorecard_vars(woe_map)
    X_woe = _to_woe_frame(df_train, woe_map, sc_vars)
    vif_woe = _vif_table(X_woe)
    print(vif_woe.to_string(index=False))

    n_hi_raw = int((vif_raw['VIF'] > 5).sum())
    n_hi_woe = int((vif_woe['VIF'] > 5).sum())

    # ── 对照诊断：VIF 与 Pearson 同源，同样会被 96/98 特殊编码的极端值污染 ──
    _hr("对照诊断：剔除 96/98 特殊编码记录后重算 VIF")
    if 'late_special_flag' in df_train.columns:
        normal = df_train[df_train['late_special_flag'] == 0]
        vif_raw_norm = _vif_table(_build_design(normal, use_log=False))
        cmp_df = vif_raw[['变量', 'VIF']].merge(
            vif_raw_norm[['变量', 'VIF']], on='变量', suffixes=('_全样本', '_剔除特殊码'))
        cmp_df.insert(1, '中文名', cmp_df['变量'].map(_cn))
        cmp_df['VIF_全样本'] = cmp_df['VIF_全样本'].round(2)
        cmp_df['VIF_剔除特殊码'] = cmp_df['VIF_剔除特殊码'].round(2)
        cmp_df = cmp_df.sort_values('VIF_全样本', ascending=False).reset_index(drop=True)
        print(cmp_df.to_string(index=False))
        vif_before = float(cmp_df['VIF_全样本'].max())
        vif_after = float(cmp_df['VIF_剔除特殊码'].max())
        print(f"""
  ── 这是一个关键的方法论提示 ──
    VIF 的计算基于多元回归的 R²，本质上仍是 **Pearson 系**的结构，
    因此它与第二部分的 Pearson 相关矩阵一样，会被极少数极端记录严重污染：
      · 全样本最大 VIF = {vif_before:.1f}；
      · 仅剔除 {int((df_train['late_special_flag'] == 1).sum())} 条（{_pct((df_train['late_special_flag'] == 1).mean(), 2)}）
        携带 96/98 特殊编码的记录后，最大 VIF 降至 {vif_after:.2f}。
    ⇒ 结论：本数据集上"原始尺度的严重共线性"主要来自这 {int((df_train['late_special_flag'] == 1).sum())} 个高杠杆点，
      而不是变量之间的真实结构关系。因此：
        ① 不应据此直接删除逾期变量（会丢掉最强信号）；
        ② 更稳妥的做法是把它们合并为"最严重逾期等级"（选项 4 的 M4 规范）；
        ③ 报告共线性证据时应同时给出"含/不含特殊编码"两套结果。
""")
        _save_table(cmp_df, 'table_vif_specialcode_check.csv')
    else:
        cmp_df = None
        print("  训练集缺少 late_special_flag 列，跳过该对照诊断。")

    print(f"""
  ── VIF 经验标准 ──
    VIF < 5      可接受，系数估计稳定
    5 ≤ VIF < 10 需关注（标准误膨胀 2.2 倍以上），解释系数时须谨慎
    VIF ≥ 10     严重共线性，系数符号可能翻转，必须处理

  ── 本次检验结论 ──
    · 原始尺度：共 {n_hi_raw} / {len(vif_raw)} 个变量 VIF > 5（其中三个逾期变量最突出）；
    · WoE 尺度：共 {n_hi_woe} / {len(vif_woe)} 个变量 VIF > 5。

  ── 为什么 WoE 变换能缓解共线性 ──
    WoE 分箱把每个变量压缩为"该箱好环比对数"这一单变量统计量，
    变量间在**取值层面**的相关性被大幅削弱；
    这正是评分卡先分箱再建模的原因：既吸收非线性与极端值，又天然抑制共线性。

  ── 若原始尺度 VIF 超标怎么办 ──
    ① 先做上面的"剔除特殊编码"对照，判断共线性是真结构还是极端值假象；
    ② 结构标志位与对应的原始变量存在"定义性相关"（如 Income_isna_flag 与 MonthlyIncome_fill），
       这类相关只需在报告中说明，不必强行删除；
    ③ 真实共线性（如同源的逾期变量）应合并为单一序数变量后重估 —— 见选项 4 的 M4。
""")
    _save_table(vif_raw.assign(尺度='原始'), 'table_vif.csv')
    _save_table(vif_woe.assign(尺度='WoE'), 'table_vif_woe.csv')
    # ── 可视化 ──
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    for ax, tab, title in [(axes[0], vif_raw, '原始尺度（OLS 变量集）'),
                           (axes[1], vif_woe, 'WoE 尺度（评分卡变量集）')]:
        lab = [VAR_CN.get(v, v) for v in tab['变量']]
        colors = ['coral' if v > 10 else ('orange' if v > 5 else 'steelblue') for v in tab['VIF']]
        bars = ax.barh(lab, tab['VIF'], color=colors, alpha=0.85, edgecolor='black')
        for b, v in zip(bars, tab['VIF']):
            ax.text(v + max(tab['VIF']) * 0.015, b.get_y() + b.get_height() / 2, f'{v:.2f}',
                    va='center', fontsize=8)
        ax.axvline(5, color='orange', linestyle='--', linewidth=1.5, label='5 需关注')
        ax.axvline(10, color='red', linestyle='--', linewidth=1.5, label='10 严重')
        ax.invert_yaxis()
        ax.set_xlabel('VIF')
        ax.set_title(f'VIF：{title}', fontsize=12)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis='x')
        ax.set_xlim(0, max(max(tab['VIF']) * 1.25, 11))
    plt.suptitle('多重共线性检验（左：原始尺度；右：WoE 尺度）', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    _finish_figure(fig, f'{FIG_PREFIX}fig02_vif.png')
    return vif_raw, vif_woe, cmp_df


# ─────────────────── 选项 4：OLS 基线回归 ───────────────────

def _late_severity(df):
    """
    "最严重逾期等级"：把三个高度同源的逾期次数变量压缩为一个有序变量。

      0 = 无任何逾期；1 = 最严重为 30-59 天；2 = 最严重为 60-89 天；3 = 有 90 天以上逾期

    为什么需要它：三个逾期次数变量刻画同一潜在构念（历史逾期严重程度），
    同时入模会产生抑制效应（某一次数变量出现负号），
    合并为序数等级后既保留"严重程度"这一核心信息，又消除共线性。
    """
    s = pd.Series(0, index=df.index)
    s = s.mask(df['NumberOfTime30-59DaysPastDueNotWorse'] > 0, 1)
    s = s.mask(df['NumberOfTime60-89DaysPastDueNotWorse'] > 0, 2)
    s = s.mask(df['NumberOfTimes90DaysLate'] > 0, 3)
    return s.astype(float)


def _build_design(df, use_log=False, flags=None, merge_late=False):
    """
    构建 OLS 设计矩阵（不含常数项，由调用方 add_constant）

      use_log    : 是否对右偏变量做 ln(1+x) 变换（缓解极端值与量纲差异）
      flags      : 追加的结构标志位（M3 用）
      merge_late : 是否把三个逾期次数变量合并为"最严重逾期等级"（M4 用）
    """
    cols = [c for c in OLS_BASE_COLS if not (merge_late and c in LATE_COLS)]
    X = pd.DataFrame(index=df.index)
    for c in cols:
        v = df[c].astype(float)
        if use_log and c in LOG_TRANSFORM:
            v = np.log1p(v)
        X[c] = v
    if merge_late:
        X['late_severity'] = _late_severity(df)
    for c in (flags or []):
        X[c] = df[c].astype(float)
    return X


def _eligible_flags(df):
    """筛选进入回归的标志位：剔除频率过低的，以及定义性共线无法识别的"""
    keep, low = [], []
    for f in STRUCT_FLAGS:
        if f in FLAG_EXCLUDE:
            continue
        (keep if df[f].mean() >= FLAG_MIN_FREQ else low).append(f)
    return keep, low


def _ols_report(X, y, model_name, use_log):
    """把 OLS 结果整理为系数表（含稳健标准误、显著性、先验方向对照）"""
    fit = sm.OLS(y, sm.add_constant(X.astype(float))).fit(cov_type='HC1')
    rows = []
    for c in X.columns:
        beta = float(fit.params[c])
        se = float(fit.bse[c])
        t = float(fit.tvalues[c])
        p = float(fit.pvalues[c])
        ci_lo, ci_hi = fit.conf_int().loc[c].tolist()
        exp_s = EXPECTED_SIGN.get(c, 0)
        if exp_s == 0:
            verdict = '不设先验（双边检验）'
        elif p >= ALPHA:
            verdict = '不显著'
        else:
            verdict = '符合先验' if np.sign(beta) == exp_s else '⚠ 与先验相反'
        if c == 'late_severity':
            transform = '序数等级(0~3)'
        elif use_log and c in LOG_TRANSFORM:
            transform = 'ln(1+x)'
        elif c.endswith('_flag'):
            transform = '0/1 标志位'
        else:
            transform = '原始尺度'
        rows.append({
            '变量': c,
            '中文名': _cn(c),
            '变换': transform,
            '系数': round(beta, 6),
            '稳健标准误': round(se, 6),
            't值': round(t, 3),
            'p值': p,
            '显著性': _stars(p),
            '95%CI下': round(ci_lo, 6),
            '95%CI上': round(ci_hi, 6),
            '先验方向': {1: '正(+)', -1: '负(−)', 0: '—'}[exp_s],
            '与先验对照': verdict,
            '模型': model_name,
        })
    return fit, pd.DataFrame(rows)


def run_ols(df_train):
    """
    选项4：OLS 线性概率模型（LPM）四套设定（逐步排除一类问题）

      M1 原始尺度           ：10 个变量原样入模，作为最朴素的基准
      M2 对数尺度           ：右偏变量取 ln(1+x)，缓解极端值与量纲差异
      M3 对数尺度 + 逾期合并 ：三个同源逾期变量合并为"最严重逾期等级"，
                              解决共线性导致的系数符号翻转（**解释性结论的主规范**）
      M4 对数尺度 + 逾期合并 + 结构标志位：
                              检验"异常/缺失本身"是否携带增量信息
    """
    y = df_train[TARGET].astype(float)
    flags, low_freq = _eligible_flags(df_train)

    _hr("OLS 基线回归（线性概率模型）")
    print(f"""
  设定说明：
    · 被解释变量为 0/1 违约标签，因此称"线性概率模型（LPM）"；
    · 全部模型使用 **HC1 稳健标准误** —— 二值被解释变量必然导致异方差，
      普通 OLS 标准误不可信（下方 Breusch-Pagan 检验会证实这一点）；
    · 结构标志位筛选规则：训练集频率 ≥ {_pct(FLAG_MIN_FREQ, 2)}；""")
    if low_freq:
        print(f"      剔除（频率过低，估计不稳定）：{', '.join(_cn(d) for d in low_freq)}")
    if FLAG_EXCLUDE:
        print(f"      剔除（与截断后的逾期次数定义性共线，线性模型中不可单独识别）："
              f"{', '.join(_cn(d) for d in FLAG_EXCLUDE)}")

    results = {}
    coef_tables = []
    model_specs = [
        ('M1 原始尺度', dict(use_log=False)),
        ('M2 对数尺度', dict(use_log=True)),
        ('M3 对数尺度+逾期合并', dict(use_log=True, merge_late=True)),
        ('M4 对数尺度+逾期合并+标志位', dict(use_log=True, merge_late=True, flags=flags)),
    ]
    for name, kw in model_specs:
        X = _build_design(df_train, **kw)
        fit, tab = _ols_report(X, y, name, kw.get('use_log', False))
        results[name] = {'fit': fit, 'X': X}
        coef_tables.append(tab)
    coef_all = pd.concat(coef_tables, ignore_index=True)

    # ── 拟合优度对比 ──
    _hr("拟合优度与诊断统计量对比")
    diag_rows = []
    for name, r in results.items():
        fit = r['fit']
        X = r['X']
        bp = het_breuschpagan(fit.resid, sm.add_constant(X.astype(float)))
        jb = jarque_bera(fit.resid)
        diag_rows.append({
            '模型': name,
            '变量数': X.shape[1],
            'R²': round(float(fit.rsquared), 5),
            '调整R²': round(float(fit.rsquared_adj), 5),
            'F统计量': round(float(fit.fvalue), 1),
            'F检验p值': f'{float(fit.f_pvalue):.3e}',
            'AIC': round(float(fit.aic), 1),
            'BIC': round(float(fit.bic), 1),
            'BP异方差p值': f'{bp[1]:.3e}',
            'JB正态性p值': f'{jb[1]:.3e}',
            '最大VIF': round(float(_vif_table(X)['VIF'].max()), 2),
        })
    diag_df = pd.DataFrame(diag_rows)
    print(diag_df.to_string(index=False))
    bp_p = float(het_breuschpagan(results['M2 对数尺度']['fit'].resid,
                                  sm.add_constant(results['M2 对数尺度']['X'].astype(float)))[1])
    r2_m2 = float(results['M2 对数尺度']['fit'].rsquared)
    r2_m3 = float(results['M3 对数尺度+逾期合并']['fit'].rsquared)
    r2_m4 = float(results['M4 对数尺度+逾期合并+标志位']['fit'].rsquared)
    _fit_m2 = results['M2 对数尺度']['fit'].fittedvalues
    pred_min, pred_max = float(_fit_m2.min()), float(_fit_m2.max())
    print(f"""
  ── 诊断解读 ──
    · BP 检验 p = {bp_p:.2e} < {ALPHA} → 强烈拒绝同方差假设。
      这是 LPM 的**结构性特征**（被解释变量是 0/1，方差随概率变化），
      不是数据缺陷；应对方式就是全局使用 HC1 稳健标准误（本文件已如此处理）。
    · JB 检验拒绝正态性同理：残差天然只有两种取值。大样本下系数估计
      仍满足渐近正态，t 检验有效（中心极限定理）。
    · R² 在 LPM 中通常偏低：本数据 M1 = {float(results['M1 原始尺度']['fit'].rsquared):.4f}、
      M2 = {r2_m2:.4f}、M3 = {r2_m3:.4f}（把三个逾期次数合并为序数等级后
      R² 大幅提升 {(r2_m3 - r2_m2) * 100:.2f} 个百分点 —— 说明线性计数形式低估了逾期风险，
      序数等级更贴近真实的"跳档式"风险结构）、
      M4 = {r2_m4:.4f}（再叠加结构标志位的增量）。
      个体违约行为含大量不可观测因素，R² 不是本部分的主要评判标准，
      **系数方向、显著性与稳健性**才是。

  ── 与"预测型模型"的分工 ──
    OLS 的作用不是追求预测精度，而是给出"在其他条件不变时"的边际效应符号与量级，
    作为后续 SHAP/ALE 解释与因果推断的参照系；真正的预测任务交给第四部分 XGBoost。
    · 证据：M2 的拟合值范围为 [{pred_min:.4f}, {pred_max:.4f}]，
      最低风险段的预测值已经为负 —— 线性概率模型允许预测值落到 [0,1] 之外，
      这是它不能直接当预测模型用的根本原因（同理也会高估极端高分段的违约率）；
      逻辑回归天然把预测限制在 (0,1)，并输出可校准的 PD，因此承担预测与评分卡的任务。
""")

    # ── M2 系数表展示 ──
    _hr("M2（对数尺度）系数明细 —— 解释性结论的主要依据")
    m2 = coef_all[coef_all['模型'] == 'M2 对数尺度'].copy()
    show = m2[['中文名', '变换', '系数', '稳健标准误', 't值', 'p值', '显著性', '与先验对照']].copy()
    show['p值'] = show['p值'].map(lambda v: f'{v:.3e}')
    print(show.to_string(index=False))

    n_sig = int((m2['显著性'] != '').sum())
    opp = m2[m2['与先验对照'].str.contains('相反')]
    top = m2.reindex(m2['系数'].abs().sort_values(ascending=False).index).head(4)
    print(f"""
  ── 系数解读要点（M2，对数尺度）──
    · {len(m2)} 个变量中 {n_sig} 个在 {_pct(ALPHA, 0)} 水平上显著；
      与先验方向相反的：{('、'.join(opp['中文名']) if len(opp) else '无')}；
    · 对数变换后，系数可解释为"变量上升 1%（连续变量）或等级上升一档
      对应的违约概率变化"，量级比原始尺度更可比；
    · 绝对影响最大的前四个变量：{', '.join(f"{r['中文名']}({r['系数']:+.4f})" for _, r in top.iterrows())}；
    · 逾期次数类变量方向为正且显著 → 历史逾期行为是最稳健的风险信号，
      与第二部分 IV 粗筛"逾期类变量 IV 极高"的结论一致。
""")

    # ── 符号翻转（抑制效应）诊断 ──
    if len(opp):
        _hr("符号翻转诊断：为什么会出现与先验相反的系数")
        names = '、'.join(opp['中文名'])
        m4 = coef_all[coef_all['模型'] == 'M3 对数尺度+逾期合并']
        sev = m4[m4['变量'] == 'late_severity'].iloc[0]
        vif_m2 = float(diag_df.loc[diag_df['模型'] == 'M2 对数尺度', '最大VIF'].iloc[0])
        print(f"""
  现象：M2 中 {names} 的系数为负且高度显著，与"逾期次数越多风险越高"的先验相反。

  原因（计量经济学中的抑制效应 / suppression effect）：
    · 三个逾期次数变量刻画的是同一个潜在构念"历史逾期严重程度"，
      它们在取值上高度同源：含 96/98 特殊编码时 Pearson 相关高达 0.98，
      原始尺度 VIF 高达 {vif_m2:.1f}（第二部分已说明该虚高由极端值造成）；
    · 同时入模时，模型只能在三者之间"分摊"同一份解释力，
      于是出现"给定 30-59 天与 90 天以上逾期次数不变，60-89 天次数越多反而越安全"
      这类无法解释的偏效应 —— 这是共线性的典型症状，不是真实的经济规律。

  处理（M3 规范）：
    · 把三个变量合并为"最严重逾期等级"（0=无逾期，1=30-59 天，2=60-89 天，3=90 天以上），
      既保留风险分级信息，又消除共线性；
    · M3 中该变量的系数 = {sev['系数']:+.6f}（p = {sev['p值']:.3e}），
      方向为正且显著，与先验一致，且 R² 反而高于 M2 —— 说明合并不仅没有损失信息，
      还纠正了错误的形式设定；
    · 结论：**报告 OLS 结论时以 M3 为准，M2 用于展示共线性的危害**。
      第四部分 XGBoost 与第五部分 ALE 的比对应以 M3 的效应方向为基准。
""")

    # ── M4 结构标志位的增量信息 ──
    m3 = coef_all[coef_all['模型'] == 'M4 对数尺度+逾期合并+标志位']
    m3_flags = m3[m3['变量'].str.endswith('_flag')]
    _hr("M4：结构标志位（异常/缺失）的增量信息")
    show3 = m3_flags[['中文名', '系数', '稳健标准误', 't值', 'p值', '显著性']].copy()
    show3['p值'] = show3['p值'].map(lambda v: f'{v:.3e}')
    print(show3.to_string(index=False))
    sig_flags = m3_flags[m3_flags['显著性'] != '']
    ru_row = m3_flags[m3_flags['变量'] == 'RU_over_limit_flag']
    if len(ru_row):
        ru_coef = float(ru_row['系数'].iloc[0])
        ru_txt = (f"额度使用率越界标志位 = {ru_coef:+.4f}，即在额度使用率同为 1（被截断）的条件下，"
                  f"曾超限的客户违约概率仍高约 {ru_coef * 100:.1f} 个百分点 —— "
                  "这正是第二部分采用「截断 + 标志位」设计所要找回的信息。")
    else:
        ru_txt = '本次无额度越界标志位。'
    print(f"""
  ── 解读 ──
    · {len(m3_flags)} 个标志位中 {len(sig_flags)} 个显著；
    · 标志位显著意味着"该异常/缺失本身"携带了超出数值本身的额外风险信息，
      这是第二部分坚持保留这些标志位（而不是简单清洗掉）的实证依据；
    · 显著者：{('、'.join(f"{r['中文名']}({r['系数']:+.5f})" for _, r in sig_flags.iterrows()) if len(sig_flags) else '无')}；
    · {ru_txt}
    · 注意：标志位与其对应的原始变量存在"定义性相关"（如 Income_isna_flag 与
      MonthlyIncome_fill），因此 M4 的最大 VIF 会明显高于 M3，
      解读标志位系数时应理解为"在数值条件下，标记本身是否仍有额外解释力"。
""")

    _save_table(coef_all, 'table_ols_coef.csv')
    _save_table(diag_df, 'table_ols_fit.csv')

    # ── 可视化：森林图 + 十分位校准 ──
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))

    ax = axes[0]
    plot_tab = m2.sort_values('系数')
    ypos = np.arange(len(plot_tab))
    for i, (_, r) in enumerate(plot_tab.iterrows()):
        color = 'steelblue' if r['系数'] > 0 else 'coral'
        ax.plot([r['95%CI下'], r['95%CI上']], [i, i], color=color, linewidth=2.4,
                solid_capstyle='round')
        ax.plot(r['系数'], i, 'o', color=color, markersize=7)
    ax.axvline(0, color='black', linewidth=1.2, linestyle='--')
    ax.set_yticks(ypos)
    ax.set_yticklabels(plot_tab['中文名'], fontsize=9)
    ax.set_xlabel('系数（95% 稳健置信区间，HC1）')
    ax.set_title('M2 对数尺度模型：系数与置信区间', fontsize=12)
    ax.grid(True, alpha=0.3, axis='x')

    ax = axes[1]
    fit2 = results['M2 对数尺度']['fit']
    pred = fit2.fittedvalues
    dec = pd.qcut(pred, 10, labels=False, duplicates='drop')
    cal = pd.DataFrame({'pred': pred, 'y': y, 'dec': dec}).groupby('dec').agg(
        平均预测=('pred', 'mean'), 实际违约率=('y', 'mean'), 样本数=('y', 'size'))
    ax.plot(cal.index, cal['实际违约率'] * 100, 'o-', color='coral', linewidth=2.2,
            markersize=8, label='实际违约率')
    ax.plot(cal.index, cal['平均预测'] * 100, 's--', color='steelblue', linewidth=2,
            markersize=7, label='OLS 平均预测')
    ax.axhline(y.mean() * 100, color='gray', linestyle=':', linewidth=1.5,
               label=f'基准 {y.mean() * 100:.2f}%')
    ax.set_xlabel('预测值十分位（0 = 最低风险）')
    ax.set_ylabel('违约率 (%)')
    ax.set_title('OLS 预测的十分位校准（训练集）', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.suptitle('OLS 线性概率模型基线', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    _finish_figure(fig, f'{FIG_PREFIX}fig03_ols_coef.png')
    return coef_all, diag_df


# ─────────────────── 选项 5：逻辑回归评分卡 ───────────────────

def _fit_logit(Xw, y):
    """在 WoE 输入上拟合逻辑回归（statsmodels 便于看系数显著性）"""
    return sm.Logit(y, sm.add_constant(Xw.astype(float))).fit(disp=0)


def _logit_coef_table(model, vars_):
    """逻辑回归系数表：系数 / 标准误 / z / p / 优势比 OR"""
    rows = []
    for c in vars_:
        beta = float(model.params[c])
        se = float(model.bse[c])
        p = float(model.pvalues[c])
        rows.append({
            '变量': c,
            '中文名': _cn(c),
            '系数': round(beta, 6),
            '标准误': round(se, 6),
            'z值': round(float(model.tvalues[c]), 3),
            'p值': p,
            '显著性': _stars(p),
            '优势比OR': round(float(np.exp(beta)), 6),
            '符号校验': '负号（符合 WoE 约定）' if beta < 0 else '⚠ 正号（需处理）',
        })
    return pd.DataFrame(rows)


def fit_scorecard(df_train, woe_map):
    """
    选项5：逻辑回归评分卡

    建模逻辑：
      · 输入为 WoE 变换后的变量（IV ≥ 0.02 者入选）；
      · 本文件的 WoE 约定为 WoE = ln(好客户占比 / 坏客户占比)，即 **WoE 越大越安全**，
        因此在"违约 = 1"的逻辑回归中，系数**应全为负**（这是评分卡的符号约定）；
        若出现正号，说明变量间仍存在残余共线或该变量信息与其它变量冲突，
        本函数会自动剔除正系数变量并重新拟合（打印前后对比）；
      · 不做重采样/加权：评分卡的目标是给出**校准的 PD**（概率），
        保持原始违约率 6.684% 才能让 PD 与真实违约频率可比。
    """
    y = df_train[TARGET].astype(float)
    sc_vars = get_scorecard_vars(woe_map)

    _hr("逻辑回归评分卡（WoE 输入）")
    print(f"""
  入选变量（IV ≥ 0.02）：{', '.join(_cn(v) for v in sc_vars)}
  被排除变量：{', '.join(_cn(v) for v in woe_map if v not in sc_vars) or '无'}

  ── 为什么用 WoE 而不是原始值 ──
    ① 分箱把非线性、极端值、缺失都转成"风险等级"，线性形式在 WoE 上才成立；
    ② WoE 变量的 VIF 全部 < 5（见选项 3），从根本上避免系数符号翻转；
    ③ WoE 是单调变换的"标准化"形式，不同量纲变量可共用同一套系数尺度，
       也便于把系数直接换算成评分卡的分数。

  ── 符号约定（评分卡行业标准）──
    WoE = ln(好客户占比 / 坏客户占比) → 取值越大越安全；
    逻辑回归建模的是"违约 = 1"的概率，因此系数应**全为负**：
    优势比 OR = exp(β) < 1，表示 WoE 每上升 1 个单位，违约几率变为原来的 OR 倍。
""")

    Xw = _to_woe_frame(df_train, woe_map, sc_vars)
    model = _fit_logit(Xw, y)
    coef_df = _logit_coef_table(model, sc_vars)

    pseudo_r2 = 1 - float(model.llf) / float(model.llnull)
    lr_p = float(model.llr_pvalue)
    print(coef_df.to_string(index=False))
    print(f"""
  ── 模型整体 ──
    · 伪 R²（McFadden）= {pseudo_r2:.4f}（0.2~0.4 已属优秀的判别力）
    · 似然比检验 p = {lr_p:.3e} → 模型整体显著
    · AIC = {float(model.aic):,.1f}，BIC = {float(model.bic):,.1f}
    · 样本量 {len(y):,}，违约 {int(y.sum()):,}（{_pct(y.mean())}）
""")

    # ── 系数符号校验与自动精简（WoE 约定下系数应为负）──
    pos = [c for c in sc_vars if float(model.params[c]) > 0]
    note = ''
    if pos:
        _hr("系数符号校验：发现正系数，自动精简后重新拟合")
        print(f"""
  ⚠ 以下变量出现正系数：{', '.join(_cn(v) for v in pos)}

    在本文件的 WoE 约定下（WoE = ln(好客户占比/坏客户占比)，越大越安全），
    正系数意味着"该变量越是好客户特征、模型给出的违约概率反而越高"，与常识矛盾，
    通常是残余共线或"该变量的信息已被其他变量吸收"所致。

    处理：从模型中剔除这些变量后重新拟合，并与原模型对比判别力。
    若精简后 AUC 基本不变，说明被剔除变量确实冗余；
    若 AUC 明显下降，则说明存在需要进一步处理的共线性（应回到选项 1 调整分箱）。
""")
        alt = [c for c in sc_vars if c not in pos]
        Xw2 = _to_woe_frame(df_train, woe_map, alt)
        model2 = _fit_logit(Xw2, y)
        auc1 = roc_auc_score(y, model.predict(sm.add_constant(Xw)))
        auc2 = roc_auc_score(y, model2.predict(sm.add_constant(Xw2)))
        print(f"  完整模型 AUC = {auc1:.6f} ｜ 精简模型 AUC = {auc2:.6f}  "
              f"（变化 {auc2 - auc1:+.6f}）")
        if auc2 >= auc1 - 0.002:
            print("  ⇒ 精简模型判别力基本无损，采用精简模型作为最终评分卡。\n")
            sc_vars, Xw, model = alt, Xw2, model2
            coef_df = _logit_coef_table(model, sc_vars)
            pseudo_r2 = 1 - float(model.llf) / float(model.llnull)
            note = f'已剔除正系数变量：{", ".join(_cn(v) for v in pos)}'
        else:
            print("  ⇒ 精简后判别力下降明显，保留完整模型，但须在报告中说明该异常。\n")
            note = f'保留完整模型；存在正系数变量：{", ".join(_cn(v) for v in pos)}（需在报告中说明）'
    else:
        note = '全部变量系数为负，符合 WoE 约定（WoE 越大越安全）'

    # ── 刻度换算 ──
    # score = A − B·ln(坏好比)；在基准点上 score = SCORE_BASE 且坏好比 = SCORE_BASE_ODDS_BAD
    B = SCORE_PDO / np.log(2)
    A = SCORE_BASE + B * np.log(SCORE_BASE_ODDS_BAD)
    const = float(model.params['const'])
    beta = {c: float(model.params[c]) for c in sc_vars}
    base_points = A - B * const

    _hr("评分卡刻度换算")
    print(f"""
  刻度参数：基准分 {SCORE_BASE} 分 @ 坏好比 {SCORE_BASE_ODDS_BAD:.4f}（即 {1 / SCORE_BASE_ODDS_BAD:.0f} 好 : 1 坏），
            PDO（Points to Double the Odds）= {SCORE_PDO}

  换算公式：
      B = PDO / ln2 = {B:.4f}
      A = 基准分 + B · ln(基准坏好比) = {A:.4f}
      总分 = A − B · ln(坏好比) = 基础分 + Σ(变量分值)
      基础分 = A − B · 截距 = {base_points:.4f}
      某变量某箱的分值 = −B · 系数 × 该箱 WoE

  概率与分数的对应：ln(坏好比) = (A − 总分) / B，PD = 1 / (1 + exp(−ln(坏好比)))
  自检：总分 = {SCORE_BASE} → PD = {1 / (1 + np.exp(-np.log(SCORE_BASE_ODDS_BAD))):.4%}
        （应等于基准坏好比 {SCORE_BASE_ODDS_BAD:.4f} 对应的 PD）
""")

    # ── 分值分配表 ──
    # 分值必须用 spec['woe']（政策后，评分卡实际使用的 WoE）计算；
    # 同时并列展示观测 WoE，便于报告里说明"缺失按最差档计分把多少分改成了多少分"。
    rows = []
    for c in sc_vars:
        spec = woe_map[c]
        for _, r in spec['bin_table'].iterrows():
            code = int(r['箱号'])
            woe_v = float(spec['woe'][code])
            woe_obs = float(spec.get('woe_observed', spec['woe']).get(code, woe_v))
            rows.append({
                '变量': c,
                '中文名': _cn(c),
                '分箱': r['分箱'],
                '样本数': int(r['样本数']),
                '箱内违约率': round(float(r['违约率']), 6),
                'WoE(观测)': round(woe_obs, 6),
                'WoE(采用)': round(woe_v, 6),
                '是否政策调整': '是' if abs(woe_v - woe_obs) > 1e-9 else '',
                '系数': round(beta[c], 6),
                '分值': round(-B * beta[c] * woe_v, 2),
            })
    points_df = pd.DataFrame(rows)
    points_df.insert(0, '类型', '变量分箱')
    base_df = pd.DataFrame([{
        '类型': '基础分', '变量': '—', '中文名': '基础分', '分箱': '—',
        '样本数': len(y), '箱内违约率': np.nan, 'WoE(观测)': np.nan, 'WoE(采用)': np.nan,
        '是否政策调整': '', '系数': np.nan, '分值': round(base_points, 2),
    }])
    scorecard_table = pd.concat([base_df, points_df], ignore_index=True)

    _hr("评分卡分值分配表（前 18 行 + 基础分）")
    show = scorecard_table.head(19).copy()
    show['箱内违约率'] = show['箱内违约率'].map(lambda v: '—' if v != v else _pct(v, 3))
    print(show.to_string(index=False))
    total_rows = int(len(scorecard_table) - 1)
    n_adjusted = int((scorecard_table['是否政策调整'] == '是').sum())
    policy_note = ('缺失按**最差档**计分（不填不能获得更高通过率）' if MISSING_POLICY == 'worst'
                   else ('缺失按**中性**计分（不加分不扣分）' if MISSING_POLICY == 'neutral'
                         else '缺失按观测 WoE 计分（研究对照，不建议上线）'))
    print(f"""
  ── 使用方式 ──
    基础分 {base_points:.2f} + 该客户各变量所在箱的分值之和 = 信用总分；
    共 {len(sc_vars)} 个变量、{total_rows} 条分箱规则
    （其中 {n_adjusted} 行为缺失政策调整行）。

  ── 缺失政策（治理要点）──
    当前政策：MISSING_POLICY = '{MISSING_POLICY}' → {policy_note}
    生效字段：{', '.join(_cn(v) for v in MISSING_POLICY_VARS) if MISSING_POLICY != 'observed' else '（无，按观测值）'}
    理由：缺失与违约的负相关经检验是选择效应（控制混杂后 OR≈0.98、匹配后差异跨 0），
          而"缺失给正分"会被策略性利用（隐藏收入 48%、隐藏受抚养人 97% 的人可获益），
          故对可由申请人控制的字段改用保守赋值。详见选项 10 的完整审计。
    （完整表见 output/econometric baseline/tables/scorecard_table.csv，可直接交付业务做规则落地。）
""")

    card = {
        'vars': sc_vars,
        'beta': beta,
        'const': const,
        'A': float(A),
        'B': float(B),
        'base_points': float(base_points),
        'pseudo_r2': float(pseudo_r2),
        'coef_table': coef_df,
        'points_table': scorecard_table,
        'note': note,
        'missing_policy': MISSING_POLICY,
        'missing_policy_vars': list(MISSING_POLICY_VARS) if MISSING_POLICY != 'observed' else [],
        'n_train': int(len(y)),
        'bad_rate_train': float(y.mean()),
        'fitted_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }
    _save_table(scorecard_table, 'scorecard_table.csv')
    _save_table(coef_df, 'table_logit_coef.csv')

    # ── 可视化：系数（优势比）条形图 ──
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    ax = axes[0]
    ct = coef_df.sort_values('系数')
    colors = ['coral' if v > 0 else 'steelblue' for v in ct['系数']]
    bars = ax.barh(ct['中文名'], ct['系数'], color=colors, alpha=0.85, edgecolor='black')
    span = float(ct['系数'].abs().max())
    for b, v, p in zip(bars, ct['系数'], ct['p值']):
        ax.text(v + span * 0.03 * (1 if v > 0 else -1), b.get_y() + b.get_height() / 2,
                f'{v:.4f}{_stars(p)}', va='center',
                ha='left' if v > 0 else 'right', fontsize=8)
    ax.axvline(0, color='black', linewidth=1)
    ax.set_xlim(min(float(ct['系数'].min()) * 1.45, -0.05),
                max(float(ct['系数'].max()) * 1.45, 0.05))
    ax.set_xlabel('逻辑回归系数（WoE 输入，WoE 越大越安全 → 系数应为负）')
    ax.set_title('评分卡系数与显著性（* p<0.1, ** p<0.05, *** p<0.01）', fontsize=12)
    ax.grid(True, alpha=0.3, axis='x')

    ax = axes[1]
    pt = points_df.copy()
    pt['abs分值'] = pt['分值'].abs()
    agg = pt.groupby('中文名')['abs分值'].sum().sort_values()
    bars = ax.barh(agg.index, agg.values, color='orange', alpha=0.85, edgecolor='black')
    for b, v in zip(bars, agg.values):
        ax.text(v + max(agg.values) * 0.02, b.get_y() + b.get_height() / 2, f'{v:.0f} 分',
                va='center', fontsize=8)
    ax.set_xlabel('该变量在评分卡中的分值跨度（绝对值合计）')
    ax.set_title('各变量的分值贡献（分值跨度越大 = 区分能力越强）', fontsize=12)
    ax.grid(True, alpha=0.3, axis='x')
    plt.suptitle('逻辑回归评分卡：系数与分值贡献', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    _finish_figure(fig, f'{FIG_PREFIX}fig04_logit_coef.png')
    return card


def _predict_pd_score(card, woe_map, df):
    """按固化评分卡计算 PD 与信用总分"""
    Xw = _to_woe_frame(df, woe_map, card['vars'])
    logit_bad = card['const'] + Xw.values.astype(float) @ np.array([card['beta'][c] for c in card['vars']])
    pd_hat = 1.0 / (1.0 + np.exp(-logit_bad))
    score = card['A'] - card['B'] * logit_bad
    return pd_hat, score


# ─────────────────── 选项 6：评分卡刻度与分数分布 ───────────────────

def show_score_scale(card, woe_map, df_train, df_valid):
    """选项6：展示分数分布、PD-分数对照表与好坏客户的分数区分度"""
    _hr("分数分布统计（训练集 / 内部测试集）")
    rows = []
    scores = {}
    for name, df in [('建模训练集', df_train), ('内部测试集', df_valid)]:
        pd_hat, score = _predict_pd_score(card, woe_map, df)
        scores[name] = score
        y = df[TARGET].values
        rows.append({
            '数据集': name,
            '平均分': round(float(score.mean()), 2),
            '标准差': round(float(score.std()), 2),
            '最小值': round(float(score.min()), 1),
            '5%分位': round(float(np.percentile(score, 5)), 1),
            '中位数': round(float(np.median(score)), 1),
            '95%分位': round(float(np.percentile(score, 95)), 1),
            '最大值': round(float(score.max()), 1),
            '好客户平均分': round(float(score[y == 0].mean()), 2),
            '坏客户平均分': round(float(score[y == 1].mean()), 2),
            '分数差(好-坏)': round(float(score[y == 0].mean() - score[y == 1].mean()), 2),
        })
    dist_df = pd.DataFrame(rows)
    print(dist_df.to_string(index=False))

    _hr("PD 与分数对照表（评分卡刻度解释）")
    # 用训练集分数的实际分位数作为对照点，避免列出业务上不会出现的极端分数
    score_grid = np.round(np.percentile(scores['建模训练集'], [1, 5, 10, 25, 50, 75, 90, 95, 99]), 0)
    odds = np.exp((card['A'] - score_grid) / card['B'])      # 坏:好
    pd_demo = odds / (1 + odds)
    ref = pd.DataFrame({
        '分数': score_grid.astype(int),
        '对应分位': ['P1', 'P5', 'P10', 'P25', 'P50', 'P75', 'P90', 'P95', 'P99'],
        '坏好比(坏:好)': [f'1 : {1 / o:.1f}' for o in odds],
        '预测违约概率PD': [f'{p:.4%}' for p in pd_demo],
    })
    print(ref.to_string(index=False))
    base_at_rate = float(np.interp(card['bad_rate_train'], pd_demo[::-1], score_grid[::-1]))
    print(f"""
  ── 刻度含义 ──
    · 基准分 {SCORE_BASE} 对应坏好比 {SCORE_BASE_ODDS_BAD:.3f}（{1 / SCORE_BASE_ODDS_BAD:.0f} 个好客户对应 1 个坏客户），
      预测 PD ≈ {SCORE_BASE_ODDS_BAD / (1 + SCORE_BASE_ODDS_BAD):.2%}；
    · 分数每增加 {SCORE_PDO} 分，坏好比减半（风险降低一半）；
    · 训练集基准违约率 {card['bad_rate_train']:.4%} 对应约 {base_at_rate:.0f} 分 ——
      即"平均水平的客户"落在 {base_at_rate:.0f} 分附近；
    · 好客户平均分 {dist_df.loc[0, "好客户平均分"]:.1f} vs 坏客户平均分 {dist_df.loc[0, "坏客户平均分"]:.1f}，
      相差 {dist_df.loc[0, "分数差(好-坏)"]:.1f} 分 —— 差值为正且越大，说明评分卡的区分能力越强。
""")
    _save_table(dist_df, 'table_score_distribution.csv')
    _save_table(ref, 'table_score_pd_map.csv')

    # ── 可视化 ──
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.6))
    y_tr = df_train[TARGET].values
    s_tr = scores['建模训练集']
    ax = axes[0]
    bins = np.linspace(np.percentile(s_tr, 0.5), np.percentile(s_tr, 99.5), 60)
    ax.hist(s_tr[y_tr == 0], bins=bins, alpha=0.6, color='steelblue', density=True,
            label=f'好客户（n={int((y_tr == 0).sum()):,}）')
    ax.hist(s_tr[y_tr == 1], bins=bins, alpha=0.6, color='coral', density=True,
            label=f'坏客户（n={int((y_tr == 1).sum()):,}）')
    ax.axvline(SCORE_BASE, color='black', linestyle='--', linewidth=1.5, label=f'基准分 {SCORE_BASE}')
    ax.set_xlabel('信用总分')
    ax.set_ylabel('密度')
    ax.set_title('评分卡分数分布（训练集）', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    data = [s_tr[y_tr == 0], s_tr[y_tr == 1]]
    bp = ax.boxplot(data, labels=['好客户', '坏客户'], patch_artist=True, widths=0.5)
    for patch, color in zip(bp['boxes'], ['steelblue', 'coral']):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel('信用总分')
    ax.set_title('好/坏客户的分数箱线图（区分度直观看）', fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    plt.suptitle('评分卡分数分布与区分度', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    _finish_figure(fig, f'{FIG_PREFIX}fig05_score_dist.png')
    return dist_df


# ─────────────────── 选项 7：内部测试集一次性评估 ───────────────────

def _auc_ks(y, p):
    """AUC / Gini / KS 及 KS 最大处对应的 PD 阈值（KS 曲线的数据一并返回）"""
    d = pd.DataFrame({'y': np.asarray(y, dtype=float), 'p': np.asarray(p, dtype=float)}).dropna()
    auc = float(roc_auc_score(d['y'], d['p']))
    d = d.sort_values('p', ascending=False).reset_index(drop=True)
    n_bad = float(d['y'].sum())
    n_good = float(len(d) - n_bad)
    cum_bad = d['y'].cumsum() / n_bad
    cum_good = (1 - d['y']).cumsum() / n_good
    gap = (cum_bad - cum_good)
    idx = int(gap.abs().idxmax())
    return {
        'auc': auc,
        'gini': 2 * auc - 1,
        'ks': float(gap.abs().max()),
        'cutoff_pd': float(d['p'].iloc[idx]),
        'cutoff_score': None,      # 由调用方按 PD→分数换算填入
        'n_bad': int(n_bad),
        'n_good': int(n_good),
        'curve': pd.DataFrame({'p': d['p'].values, 'cum_bad': cum_bad.values,
                               'cum_good': cum_good.values}),
    }


def _risk_decile_table(y, p, score, n=10):
    """风险十分位表：D1 = 预测风险最高的十分位；给出 Lift 与累计捕获率"""
    d = pd.DataFrame({'y': np.asarray(y, dtype=float), 'p': np.asarray(p, dtype=float),
                      'score': np.asarray(score, dtype=float)}).dropna()
    d['rank'] = d['p'].rank(method='first', ascending=False)
    d['decile'] = np.minimum((d['rank'] - 1) // (len(d) / n), n - 1).astype(int) + 1
    g = d.groupby('decile').agg(样本数=('y', 'size'), 违约数=('y', 'sum'),
                                平均预测PD=('p', 'mean'), 实际违约率=('y', 'mean'),
                                平均分数=('score', 'mean'))
    base_rate = d['y'].mean()
    g['提升度Lift'] = g['实际违约率'] / base_rate
    g['累计样本占比'] = g['样本数'].cumsum() / len(d)
    g['累计违约捕获率'] = g['违约数'].cumsum() / d['y'].sum()
    g.index = [f'D{i}(最高风险)' if i == 1 else (f'D{i}(最低风险)' if i == n else f'D{i}')
               for i in g.index]
    out = g.reset_index().rename(columns={'index': '风险分层'})
    out['平均预测PD'] = out['平均预测PD'].round(6)
    out['实际违约率'] = out['实际违约率'].round(6)
    out['平均分数'] = out['平均分数'].round(2)
    out['提升度Lift'] = out['提升度Lift'].round(3)
    out['累计样本占比'] = out['累计样本占比'].round(4)
    out['累计违约捕获率'] = out['累计违约捕获率'].round(4)
    return out


def evaluate_scorecard(card, woe_map, df_train, df_valid):
    """
    选项7：在内部测试集上做**一次性**评估（不参与任何训练或调参）

    报告：AUC / Gini / KS、KS 最优切点下的混淆矩阵、风险十分位 Lift 与累计捕获率、
          PD 校准、分数分布 PSI（训练集 vs 内部测试集）。
    """
    _hr("评分卡评估：训练集 vs 内部测试集")
    res = {}
    for name, df in [('建模训练集', df_train), ('内部测试集', df_valid)]:
        pd_hat, score = _predict_pd_score(card, woe_map, df)
        m = _auc_ks(df[TARGET].values, pd_hat)
        m['cutoff_score'] = float(card['A'] - card['B'] * np.log(m['cutoff_pd'] / (1 - m['cutoff_pd'])))
        res[name] = {'pd': pd_hat, 'score': score, **m}

    rows = []
    for name in ['建模训练集', '内部测试集']:
        m = res[name]
        rows.append({
            '数据集': name,
            '样本数': len(m['pd']),
            '违约数': m['n_bad'],
            'AUC': round(m['auc'], 6),
            'Gini': round(m['gini'], 6),
            'KS': round(m['ks'], 6),
            'KS最优PD阈值': round(m['cutoff_pd'], 6),
            '对应分数阈值': round(m['cutoff_score'], 1),
        })
    metrics_df = pd.DataFrame(rows)
    print(metrics_df.to_string(index=False))

    train_ks, valid_ks = res['建模训练集']['ks'], res['内部测试集']['ks']
    train_auc, valid_auc = res['建模训练集']['auc'], res['内部测试集']['auc']
    print(f"""
  ── 判别力解读（评分卡行业经验标准）──
    KS  < 0.20  区分能力弱；0.20~0.40 可接受；0.40~0.60 良好；> 0.60 优秀
    AUC 0.5 无区分；0.6~0.7 一般；0.7~0.8 良好；> 0.8 优秀

    本次结果：内部测试集 AUC = {valid_auc:.4f}、KS = {valid_ks:.4f}
    训练集 AUC = {train_auc:.4f}、KS = {train_ks:.4f}
    泛化差距：AUC 差 {train_auc - valid_auc:+.4f}、KS 差 {train_ks - valid_ks:+.4f}

  ── 为什么泛化差距几乎为 0 ──
    · 评分卡只有 {len(card['vars'])} 个变量、每个变量 2~5 个箱，参数量极小（≈ 十几个自由度），
      过拟合风险很低；
    · 分箱与 WoE 都在训练集上估计，测试集只是"套用同一套规则"，
      这本身就是最严格的一次性检验（无任何信息泄露）；
    · 这也解释了为什么风控行业至今仍把评分卡作为基准模型：
      判别力略低于复杂模型，但**稳定、可解释、易于监控**。
""")

    # ── KS 最优切点下的混淆矩阵（阈值来自训练集，避免用测试集选阈值）──
    _hr("KS 最优切点下的拒绝策略（阈值取自训练集，应用于内部测试集）")
    thr_score = res['建模训练集']['cutoff_score']
    cut_rows = []
    for name in ['建模训练集', '内部测试集']:
        m = res[name]
        y = (df_train if name == '建模训练集' else df_valid)[TARGET].values
        reject = m['score'] < thr_score
        n_rej = int(reject.sum())
        bad_in_rej = int(y[reject].sum())
        bad_total = int(y.sum())
        cut_rows.append({
            '数据集': name,
            '分数阈值': round(thr_score, 1),
            '拒绝率': _pct(reject.mean(), 2),
            '拒绝组违约率': _pct(y[reject].mean(), 3) if n_rej else '—',
            '通过组违约率': _pct(y[~reject].mean(), 3),
            '坏客户捕获率(召回)': _pct(bad_in_rej / bad_total, 2) if bad_total else '—',
            '拒绝组精确率': _pct(bad_in_rej / n_rej, 2) if n_rej else '—',
            '提升度': round((y[reject].mean() / y.mean()) if n_rej else np.nan, 3),
        })
    cut_df = pd.DataFrame(cut_rows)
    print(cut_df.to_string(index=False))
    print("""
  ── 阈值选择说明 ──
    · 阈值来自**训练集**的 KS 最大点，再原样应用到内部测试集 ——
      这保证"选阈值"这一步也没有用到测试集信息；
    · 拒绝率与捕获率是一对权衡：阈值越高（越宽松）→ 拒绝率低、捕获的坏客户少；
      阈值越低（越严格）→ 拒绝率高、误拒的好客户也增多。
      第八部分会在此基础上结合业务成本做精细化阈值决策。
""")

    # ── 风险十分位 ──
    _hr("风险十分位表（内部测试集）")
    dec = _risk_decile_table(df_valid[TARGET].values, res['内部测试集']['pd'],
                            res['内部测试集']['score'])
    print(dec.to_string(index=False))
    top1 = dec.iloc[0]
    top1_share = float(top1['样本数']) / float(dec['样本数'].sum())
    print(f"""
  ── Lift 解读 ──
    · 最高风险十分位 D1：样本占比 {_pct(top1_share, 1)}，
      实际违约率 {top1['实际违约率']:.4%}，是整体基准的 {top1['提升度Lift']:.2f} 倍；
    · 最危险的 30% 客户捕获了 {dec.iloc[2]['累计违约捕获率']:.2%} 的违约客户，
      说明评分卡可以在保持较低拒绝率的前提下拦截大部分风险。
""")

    # ── PD 校准与分数 PSI ──
    _hr("PD 校准与分数稳定性（PSI）")
    cal_show = dec[['风险分层', '平均预测PD', '实际违约率', '样本数']].copy()
    cal_show['偏差(实际-预测)'] = (cal_show['实际违约率'] - cal_show['平均预测PD']).round(6)
    print(cal_show.to_string(index=False))
    mean_pd = float(res['内部测试集']['pd'].mean())
    actual = float(df_valid[TARGET].mean())
    psi_score, psi_detail = P2.compute_psi(pd.Series(res['建模训练集']['score']),
                                           pd.Series(res['内部测试集']['score']))
    print(f"""
  ── 校准结论 ──
    · 内部测试集平均预测 PD = {mean_pd:.4%}，实际违约率 = {actual:.4%}，
      整体偏差 {mean_pd - actual:+.4%} → {'校准良好（偏差 < 0.5 个百分点）'
      if abs(mean_pd - actual) < 0.005 else '存在系统性偏差，需重新校准截距'};
    · 分十位看，高分区（D1~D3）偏差略{'高' if cal_show['偏差(实际-预测)'].head(3).mean() > 0 else '低'}，
      低风险区偏差较小，说明评分卡在中低风险段更可靠。

  ── 分数稳定性 ──
    · 训练集 vs 内部测试集 分数 PSI = {psi_score:.5f}
      （判定标准：< 0.1 稳定；0.1~0.25 轻微偏移；≥ 0.25 显著偏移）
    · {'✓ 两批数据分数分布高度一致，评分卡可直接上线；' if psi_score < 0.1 else '⚠ 分数分布存在偏移，上线前需排查原因。'}
""")

    _save_table(metrics_df, 'table_score_metrics.csv')
    _save_table(cut_df, 'table_score_cutoff.csv')
    _save_table(dec, 'table_score_deciles.csv')
    _save_table(psi_detail, 'table_score_psi_detail.csv')

    # ── 可视化 1：ROC + KS 曲线 ──
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    ax = axes[0]
    from sklearn.metrics import roc_curve
    for name, color in [('建模训练集', 'steelblue'), ('内部测试集', 'coral')]:
        m = res[name]
        y = (df_train if name == '建模训练集' else df_valid)[TARGET].values
        fpr, tpr, _ = roc_curve(y, m['pd'])
        ax.plot(fpr, tpr, color=color, linewidth=2.2,
                label=f"{name}  AUC = {m['auc']:.4f}")
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.2, label='随机猜测')
    ax.set_xlabel('假正率 FPR')
    ax.set_ylabel('真正率 TPR')
    ax.set_title('ROC 曲线', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    curve = res['内部测试集']['curve']
    x = np.arange(len(curve)) / len(curve)
    ax.plot(x, curve['cum_bad'] * 100, color='coral', linewidth=2.2, label='坏客户累计占比')
    ax.plot(x, curve['cum_good'] * 100, color='steelblue', linewidth=2.2, label='好客户累计占比')
    ks_i = int((curve['cum_bad'] - curve['cum_good']).abs().idxmax())
    ax.vlines(x[ks_i], curve['cum_good'].iloc[ks_i] * 100, curve['cum_bad'].iloc[ks_i] * 100,
              color='black', linewidth=2.5, label=f"KS = {res['内部测试集']['ks']:.4f}")
    ax.set_xlabel('按 PD 从高到低排序的样本累计占比')
    ax.set_ylabel('累计占比 (%)')
    ax.set_title('KS 曲线（内部测试集）', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.suptitle('评分卡判别力评估', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    _finish_figure(fig, f'{FIG_PREFIX}fig06_roc_ks.png')

    # ── 可视化 2：Lift 柱状 + 校准散点 ──
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    ax = axes[0]
    colors = ['coral'] + ['orange'] * (len(dec) - 1)
    bars = ax.bar(dec['风险分层'], dec['提升度Lift'], color=colors, alpha=0.85, edgecolor='black')
    ax.axhline(1.0, color='black', linestyle='--', linewidth=1.5, label='基准 Lift = 1')
    for b, v in zip(bars, dec['提升度Lift']):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.06, f'{v:.2f}', ha='center', fontsize=8)
    ax.set_ylabel('Lift（该层违约率 / 整体违约率）')
    ax.set_title('风险十分位的提升度（内部测试集）', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.tick_params(axis='x', rotation=20)

    ax = axes[1]
    lim = float(max(dec['平均预测PD'].max(), dec['实际违约率'].max())) * 1.10
    ax.plot([0, lim], [0, lim], 'k--', linewidth=1.2, label='完美校准线（45°）')
    ax.scatter(dec['平均预测PD'], dec['实际违约率'], s=70, color='coral', zorder=3,
               edgecolor='black')
    for _, r in dec.iterrows():
        ax.annotate(str(r['风险分层']).split('(')[0], (r['平均预测PD'], r['实际违约率']),
                    textcoords='offset points', xytext=(7, -3), fontsize=7)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel('平均预测 PD')
    ax.set_ylabel('实际违约率')
    ax.set_title('PD 校准图（内部测试集，按风险十分位）', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.suptitle('评分卡 Lift 与校准', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    _finish_figure(fig, f'{FIG_PREFIX}fig07_lift_calibration.png')

    # ── 可视化 3：分数 PSI ──
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(psi_detail))
    ax.bar(x - 0.2, psi_detail['训练集占比'] * 100, 0.4, label='建模训练集', color='steelblue',
           alpha=0.85)
    ax.bar(x + 0.2, psi_detail['测试集占比'] * 100, 0.4, label='内部测试集', color='coral',
           alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([str(s)[:24] for s in psi_detail['箱']], rotation=45, ha='right', fontsize=7)
    ax.set_ylabel('分数箱内样本占比 (%)')
    ax.set_title(f'分数分布稳定性：训练集 vs 内部测试集（PSI = {psi_score:.5f}）', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    _finish_figure(fig, f'{FIG_PREFIX}fig08_score_psi.png')

    return {'metrics': metrics_df, 'cutoff': cut_df, 'deciles': dec,
            'psi_score': psi_score, 'psi_detail': psi_detail,
            'res': res, 'thr_score': thr_score}


# ─────────────────── 选项 8：导出评分卡对象与预测结果 ───────────────────

def export_artifacts(card, woe_map, eval_res, df_train, df_valid, df_test, woe_map_observed=None):
    """选项8：固化评分卡对象（pickle）并输出带 PD / 分数的预测文件"""
    _hr("导出评分卡对象与预测结果")

    # ── 1) 评分卡对象（第四、五、八部分复用）──
    lean_map = {}
    for c, spec in woe_map.items():
        lean_map[c] = {k: v for k, v in spec.items() if k != 'bin_table'}

    # 政策影响（observed 版对照，用于报告与后续部分判断"用的是哪一版卡片"）
    policy_impact = {}
    policy_tbl = None
    if woe_map_observed is not None:
        _hr("缺失政策影响（评分卡前后对比）")
        policy_tbl = policy_impact_table(df_train, df_valid, woe_map_observed, verbose=True)
        obs = policy_tbl.iloc[0]
        cur = policy_tbl[policy_tbl['缺失政策'].str.startswith(MISSING_POLICY)]
        if len(cur):
            cur = cur.iloc[0]
            policy_impact = {
                'observed_auc': float(obs['AUC(内部测试)']),
                'policy_auc': float(cur['AUC(内部测试)']),
                'delta_auc': float(cur['AUC(内部测试)'] - obs['AUC(内部测试)']),
                'observed_ks': float(obs['KS(内部测试)']),
                'policy_ks': float(cur['KS(内部测试)']),
                'delta_ks': float(cur['KS(内部测试)'] - obs['KS(内部测试)']),
                'observed_incentive_index': float(obs['激励指数合计(分)']),
                'policy_incentive_index': float(cur['激励指数合计(分)']),
                'observed_flippers': int(obs['越线人数']),
                'policy_flippers': int(cur['越线人数']),
            }
            print(f"""
  ── 政策代价一览 ──
    · AUC：observed {policy_impact['observed_auc']:.5f} → {MISSING_POLICY} {policy_impact['policy_auc']:.5f}
      （Δ {policy_impact['delta_auc']:+.5f}）；
    · KS ：observed {policy_impact['observed_ks']:.5f} → {MISSING_POLICY} {policy_impact['policy_ks']:.5f}
      （Δ {policy_impact['delta_ks']:+.5f}）；
    · 激励指数：{policy_impact['observed_incentive_index']:.3f} → {policy_impact['policy_incentive_index']:.3f}；
    · 可越线人数：{policy_impact['observed_flippers']:,} → {policy_impact['policy_flippers']:,}。
    结论：用上述判别力损失，换掉"不填字段即可提高通过率"的整个套利面。
""")
        _save_table(policy_tbl, 'table_policy_comparison.csv')

    obj = {
        'meta': {
            'part': '第三部分 计量经济学基线：OLS + WOE/IV + 逻辑回归评分卡',
            'exported_at': card['fitted_at'],
            'train_rows': card['n_train'],
            'train_bad_rate': card['bad_rate_train'],
            'score_config': {'base_score': SCORE_BASE, 'base_odds_bad': SCORE_BASE_ODDS_BAD,
                             'pdo': SCORE_PDO, 'A': card['A'], 'B': card['B']},
            'cutoff_score': float(eval_res['thr_score']),
            'note': card['note'],
            'missing_policy': MISSING_POLICY,
            'missing_policy_vars': list(MISSING_POLICY_VARS) if MISSING_POLICY != 'observed' else [],
            'missing_policy_note': {
                'observed': '缺失按观测 WoE 计分（研究对照，不建议上线：会被策略性利用）',
                'neutral': '缺失按中性计分（WoE 取 min(0, 观测值)，不奖励也不惩罚）',
                'worst': '缺失按该变量最差档计分（不填不能获得更高通过率）',
            }[MISSING_POLICY],
            'missing_policy_impact': policy_impact,
        },
        'woe_map': lean_map,                     # 分箱切点 + WoE 映射（政策后，防止规则漂移）
        'vars': card['vars'],
        'beta': card['beta'],
        'const': card['const'],
        'base_points': card['base_points'],
        'metrics': {
            'train_auc': float(eval_res['metrics'].loc[0, 'AUC']),
            'valid_auc': float(eval_res['metrics'].loc[1, 'AUC']),
            'train_ks': float(eval_res['metrics'].loc[0, 'KS']),
            'valid_ks': float(eval_res['metrics'].loc[1, 'KS']),
            'score_psi': float(eval_res['psi_score']),
        },
    }
    _save_pickle(obj, 'scorecard_objects.pkl')

    # ── 2) 预测结果（内部测试集 / 无标签测试集）──
    for name, df, fname in [('内部测试集', df_valid, 'credit_valid_scored.csv'),
                            ('cs-test 无标签测试集', df_test, 'credit_test_scored.csv')]:
        pd_hat, score = _predict_pd_score(card, woe_map, df)
        out = pd.DataFrame({'Id': df.index if df.index.name else np.arange(len(df)),
                            'PD': np.round(pd_hat, 8),
                            '信用总分': np.round(score, 2)})
        out['风险十分位'] = pd.qcut(
            pd.Series(pd_hat).rank(method='first', ascending=False), 10,
            labels=[f'D{i}' for i in range(1, 11)]).astype(str).values
        out['是否拒绝'] = (score < eval_res['thr_score']).astype(int)
        if TARGET in df.columns and df[TARGET].notna().all():
            out['真实标签'] = df[TARGET].values
        path = os.path.join(DATA_DIR, fname)
        out.to_csv(path, index=False, encoding='utf-8-sig')
        print(f"  [预测已保存] {path}  ({len(out):,} 行)")
        print(f"               列：Id, PD, 信用总分, 风险十分位, 是否拒绝"
              f"（拒绝 = 总分 < {eval_res['thr_score']:.1f}）"
              f"{'，真实标签' if '真实标签' in out.columns else ''}")

    print(f"""
  ── 交付物清单（output/econometric baseline/ 下按类型分目录）──
    data/（对象与预测结果）
    · data/scorecard_objects.pkl   评分卡对象：分箱切点 + WoE 映射 + 系数 + 刻度参数 + 指标
                                   + 缺失政策（meta.missing_policy / missing_policy_impact）
                                   （第四/五部分直接 pickle.load 复用，禁止重新拟合）
    · data/credit_valid_scored.csv 内部测试集预测（PD / 总分 / 风险十分位 / 是否拒绝）
    · data/credit_test_scored.csv  cs-test 预测（同上，无真实标签）
    tables/（表格）
    · tables/scorecard_table.csv   评分卡分值分配表（含"WoE(观测)/WoE(采用)/是否政策调整"列）
    · tables/table_woe_final.csv / table_bin_summary.csv      分箱与 WoE/IV 明细
    · tables/table_vif.csv / table_vif_specialcode_check.csv  VIF 与极端值对照诊断
    · tables/table_ols_coef.csv / table_ols_fit.csv           OLS 系数与诊断
    · tables/table_logit_coef.csv                            评分卡系数表
    · tables/table_score_metrics.csv / table_score_cutoff.csv / table_score_deciles.csv
    · tables/table_score_psi_detail.csv / table_score_distribution.csv / table_score_pd_map.csv
    · tables/table_policy_comparison.csv                     缺失政策对比（判别力代价 vs 激励消除）
    · 缺失审计（选项 10 单独输出）：tables/table_missing_selection_audit.csv
      / table_missing_mechanism.csv / table_gaming_exposure_*.csv / table_gaming_scenarios.csv
      / table_missing_monitor_baseline.csv / table_missing_policy_detail.csv
    figs/（图像）
    · figs/p3_fig01 ~ p3_fig09                         全部图表（p3_ 前缀避免与第二部分重名）
""")


# ─────────────────── 选项 9：完整结论摘要 ───────────────────

def show_summary(card, woe_map, bin_summary, eval_res, coef_ols, df_train,
                 vif_woe=None, vif_cmp=None, audit=None):
    """选项9：汇总第三部分的全部结论，并给出与第四、五部分的衔接约定"""
    _hr("第三部分 计量经济学基线 —— 完整结论")
    mtr = eval_res['metrics']
    sc_vars = card['vars']
    top_iv = bin_summary.head(4)
    m3 = coef_ols[coef_ols['模型'] == 'M3 对数尺度+逾期合并']
    sev = m3[m3['变量'] == 'late_severity']
    ru = m3[m3['变量'] == 'RevolvingUtilizationOfUnsecuredLines']
    age = m3[m3['变量'] == 'age']
    inc = m3[m3['变量'] == 'MonthlyIncome_fill']

    # 缺失组 vs 完整组违约率（缺失方向为"更低"，与直觉相反但可解释）
    m_inc = df_train['MonthlyIncome'].isna()
    r_na = float(df_train.loc[m_inc, TARGET].mean())
    r_ok = float(df_train.loc[~m_inc, TARGET].mean())
    n_special = int((df_train['late_special_flag'] == 1).sum())

    vif_max_woe = float(vif_woe['VIF'].max()) if vif_woe is not None else np.nan
    if vif_cmp is not None:
        vif_max_raw = float(vif_cmp['VIF_全样本'].max())
        vif_max_norm = float(vif_cmp['VIF_剔除特殊码'].max())
        vif_txt = (f"原始尺度 VIF 最大达 {vif_max_raw:.1f}，但剔除 {n_special} 条 96/98 特殊编码记录后"
                   f"骤降至 {vif_max_norm:.2f} —— 证明该「严重共线性」主要由极端值造成，"
                   f"而非变量间的真实结构关系")
    else:
        vif_txt = f"原始尺度 VIF 受 {n_special} 条 96/98 特殊编码记录影响显著偏高（详见选项 3）"
    print(f"""
  1. 最优分箱与变量筛选
  ─────────────────────────────────────────────
    · 10 个变量全部完成 ChiMerge 卡方分箱（≤ {MAX_BINS} 箱、每箱占比 ≥ {_pct(MIN_BIN_PCT, 0)}、违约率单调）；
    · IV 排名前四：{', '.join(f"{r['中文名']}({r['IV']:.4f})" for _, r in top_iv.iterrows())}；
    · 2 个变量（负债率、房地产贷款数）在单调约束下 IV 跌破 0.02 → 剔除出评分卡，
      但在 OLS 与第四部分 XGBoost 中保留，用于量化「单调约束带来的信息损失」；
    · 2 个缺失变量（月收入、受抚养人数）保留独立缺失箱，但**不采用观测 WoE 计分**：
      缺失组违约率虽更低（月收入缺失 {_pct(r_na)} vs 完整 {_pct(r_ok)}），
      经检验这是构成效应而非风险规律，因此按缺失政策把它改为「最差档」赋值（见第 6 节）。

  2. 多重共线性的重要发现
  ─────────────────────────────────────────────
    · {vif_txt}；
    · WoE 尺度 VIF 全部 < 5（最大 {vif_max_woe:.2f}），评分卡从根本上规避了共线性问题。

  3. OLS 基线（M3 为解释性主规范）
  ─────────────────────────────────────────────
    · 额度使用率：系数 {float(ru['系数'].iloc[0]):+.6f}（p = {float(ru['p值'].iloc[0]):.2e}）→ 越依赖额度风险越高；
    · 年龄：系数 {float(age['系数'].iloc[0]):+.6f}（p = {float(age['p值'].iloc[0]):.2e}）→ 年龄越大风险越低；
    · 月收入：系数 {float(inc['系数'].iloc[0]):+.6f}（p = {float(inc['p值'].iloc[0]):.2e}）→ 收入越高风险越低；
    · 最严重逾期等级：系数 {float(sev['系数'].iloc[0]):+.6f}（p = {float(sev['p值'].iloc[0]):.2e}）→
      从无逾期到 90 天以上逾期，违约概率逐级跃升，是**最强且最稳健**的风险维度；
    · 三个逾期次数变量若同时入模会出现符号翻转（M2 中「逾期60-89天次数」为负），
      这是共线性导致的抑制效应 → **效应方向的报告以 M3 为准**；
    · 结构标志位（M4）显著者说明「异常/缺失本身」携带增量信息：
      额度越界客户在额度使用率同为 1 的条件下违约概率仍更高，
      印证了第二部分「截断 + 标志位」的设计意图。

  4. 评分卡（WoE 逻辑回归）
  ─────────────────────────────────────────────
    · 入选 {len(sc_vars)} 个变量：{', '.join(_cn(v) for v in sc_vars)}；
    · 伪 R² = {card['pseudo_r2']:.4f}；{card['note']}；
    · 刻度：基准分 {SCORE_BASE} @ 坏好比 {SCORE_BASE_ODDS_BAD:.3f}，PDO = {SCORE_PDO}；
      基础分 {card['base_points']:.2f}，客户总分 = 基础分 + Σ 各变量所在箱分值；
    · 不做重采样：保持原始违约率 {card['bad_rate_train']:.4%}，PD 才能与真实违约频率直接比较。

  5. 内部测试集一次性评估（不参与训练）
  ─────────────────────────────────────────────
    · AUC = {float(mtr.loc[1, 'AUC']):.4f}，Gini = {float(mtr.loc[1, 'Gini']):.4f}，KS = {float(mtr.loc[1, 'KS']):.4f}；
    · 训练集 vs 测试集：AUC 差 {float(mtr.loc[0, 'AUC']) - float(mtr.loc[1, 'AUC']):+.4f}，
      KS 差 {float(mtr.loc[0, 'KS']) - float(mtr.loc[1, 'KS']):+.4f} → 几乎无过拟合；
    · KS 最优切点（取自训练集）= {eval_res['thr_score']:.1f} 分，
      在内部测试集上的拒绝率与坏客户捕获率见选项 7 的表格；
    · 分数 PSI = {eval_res['psi_score']:.5f} → 两批数据分数分布稳定，评分卡可直接上线；
    · PD 校准：平均预测 PD 与实际违约率的偏差见选项 7，整体校准良好。

  6. 缺失策略与激励相容性（本部分的方法论贡献）
  ─────────────────────────────────────────────
    · 观测事实：缺失组违约率更低（月收入缺失 {_pct(r_na)} vs 完整 {_pct(r_ok)}），
      但这是**构成效应**而非风险规律：
      控制人口/信贷史协变量后 OR≈0.98（p>0.4），倾向得分匹配后差异跨 0，
      且在年龄<35、额度使用率最高四分位、有逾期史的高风险层**符号直接翻正**；
    · 激励问题：若按观测 WoE 发分，缺失箱变为正分
      （收入 +2.33 分、受抚养人 +2.74 分），"故意不填"可提高通过率 ——
      {('理性隐藏下 ' + f"{audit['policy_comparison'].iloc[0]['越线人数']:,}" + ' 人可越线，其真实违约率是通过组的 '
        + f"{audit['policy_comparison'].iloc[0]['越线者违约率/通过组']}" + ' 倍，'
        + '而 AUC/KS/PSI 全部不报警。') if audit else '理性隐藏下会有上千人靠留空越线，且判别力指标不报警（详见选项 10）。'}
    · 处置：对可由申请人控制的字段（{', '.join(_cn(v) for v in MISSING_POLICY_VARS)}）
      采用 MISSING_POLICY = '{MISSING_POLICY}'，即缺失按该变量**最差档**计分；
      政策在逻辑回归拟合之前生效，分值表 / PD / 评估 / 导出的 pkl 全链路一致。
    {('代价与收益：AUC ' + f"{audit['policy_comparison'].iloc[0]['AUC(内部测试)']:.5f}" + ' → '
      + f"{audit['policy_comparison'][audit['policy_comparison']['缺失政策'].str.startswith(MISSING_POLICY)].iloc[0]['AUC(内部测试)']:.5f}" + '，'
      + '激励指数 ' + f"{audit['incentive_index_observed']:.3f}" + ' → '
      + f"{audit['incentive_index_current']:.3f}" + '，可越线人数 → '
      + f"{audit['policy_comparison'][audit['policy_comparison']['缺失政策'].str.startswith(MISSING_POLICY)].iloc[0]['越线人数']}" + '。')
     if audit else '政策代价与收益的量化对比见选项 10 的政策对照表（实测约 −0.0007 AUC）。'}
    · ⚠ 使用提醒：政策后的缺失行 PD 是**决策分**（偏保守），不是校准概率；
      第六部分因果推断与第七部分样本量估算应使用观测基准违约率或纯拟合 PD，不要混用。

  7. 与后续部分的衔接
  ─────────────────────────────────────────────
    · 第四部分 XGBoost：使用同一训练/验证划分；用本部分的 AUC/KS 作为**基准线**
      （XGBoost 若不能显著超越 {float(mtr.loc[1, 'AUC']):.4f}，说明上复杂模型不值得）；
    · 第五部分 SHAP/ALE：以本部分 M3 的系数方向为「效应方向基准」，
      与 XGBoost 的 SHAP 方向比对，不一致处交给 ALE 仲裁；
    · 第八部分决策流：直接复用本部分的 scorecard_objects.pkl（分值表 + 切点），
      与 XGBoost 的 PD 做双模型融合；
    · 本部分固化了两个对象：scorecard_objects.pkl（评分卡）与
      table_woe_final.csv（WoE 映射明细），所有下游复用禁止重新拟合。
""")
    print("=" * 68)


# ─────────────────── 选项 10：缺失策略与博弈审计 ───────────────────
# 本节把原先独立的两份诊断脚本（_missing_selection_check.py 与 _gaming_incentive_check.py）
# 的核心逻辑并入主流程，成为可重复运行的一步：
#   ① 选择性检验：缺失与违约的负相关是"风险规律"还是"构成效应"；
#   ② 数据语义证据：缺失是否连带污染了其它变量（DebtRatio 的分母问题）；
#   ③ 博弈暴露：不填能拿多少分、多少人获益；
#   ④ 情景压力测试：理性隐藏下通过率与真实违约率如何变化（并证明指标不报警）；
#   ⑤ 政策对比：判别力代价 vs 激励消除效果；
#   ⑥ 上线监控指标与阈值建议。

def _audit_feats(df):
    """构造选择性检验用的派生特征（列名不含连字符，便于 formula 写法）"""
    x = df.copy()
    x['ru_l'] = np.log1p(np.clip(x['RevolvingUtilizationOfUnsecuredLines'].astype(float), 0, None))
    x['l30'] = x['NumberOfTime30-59DaysPastDueNotWorse'].astype(float)
    x['l60'] = x['NumberOfTime60-89DaysPastDueNotWorse'].astype(float)
    x['l90'] = x['NumberOfTimes90DaysLate'].astype(float)
    x['open_lines'] = x['NumberOfOpenCreditLinesAndLoans'].astype(float)
    x['re_lines'] = x['NumberRealEstateLoansOrLines'].astype(float)
    x['late_special_flag'] = x['late_special_flag'].astype(float)
    x['age'] = x['age'].astype(float)
    return x


def _audit_feats_full(df):
    """在基础特征上追加 DebtRatio 及其质量标志（用于展示"分母污染"）"""
    x = _audit_feats(df)
    x['dr_l'] = np.log1p(np.clip(x['DebtRatio'].astype(float), 0, None))
    x['dependents_l'] = x['NumberOfDependents_fill'].astype(float)
    x['DebtRatio_unreliable_flag'] = x['DebtRatio_unreliable_flag'].astype(float)
    x['RU_over_limit_flag'] = x['RU_over_limit_flag'].astype(float)
    x['age_isna_flag'] = x['age_isna_flag'].astype(float)
    return x


def _two_by_two(df, flag):
    """缺失组 vs 完整组：违约率差（含 95%CI）、OR、卡方 p 值"""
    m = df[flag].astype(int) == 1
    n1, b1 = int(m.sum()), int(df.loc[m, TARGET].sum())
    n0, b0 = int((~m).sum()), int(df.loc[~m, TARGET].sum())
    if min(n1, n0) == 0:
        return None
    p1, p0 = b1 / n1, b0 / n0
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    a_, b_, c_, d_ = n1 - b1, b1, n0 - b0, b0
    or_ = (b_ / a_) / (d_ / c_) if min(a_, c_, d_) > 0 else np.nan
    chi2, p = stats.chi2_contingency(np.array([[a_, b_], [c_, d_]], dtype=float),
                                     correction=False)[:2]
    return {'缺失组N': n1, '缺失组违约率': p1, '完整组N': n0, '完整组违约率': p0,
            '违约率差(pp)': (p1 - p0) * 100,
            'CI下(pp)': (p1 - p0 - 1.96 * se) * 100,
            'CI上(pp)': (p1 - p0 + 1.96 * se) * 100,
            'OR(缺失vs完整)': or_, 'p值': p}


def _adjusted_missing_or(df, flag, covars):
    """控制协变量后的缺失 OR（logit）"""
    d = df.copy()
    d['_mflag'] = d[flag].astype(float)
    res = smf.logit(f"{TARGET} ~ _mflag + " + " + ".join(covars), data=d).fit(disp=0)
    ci = res.conf_int().loc['_mflag']
    return {'OR(调整后)': float(np.exp(res.params['_mflag'])),
            'CI下': float(np.exp(ci[0])), 'CI上': float(np.exp(ci[1])),
            'p值': float(res.pvalues['_mflag'])}


def _psm_missing_effect(df, flag, covars, caliper_sd=PSM_CALIPER_SD):
    """倾向得分 1:1 最近邻匹配后的缺失组—对照组违约率差"""
    d = df.copy()
    d['_mflag'] = d[flag].astype(float)
    ps = smf.logit(f"_mflag ~ " + " + ".join(covars), data=d).fit(disp=0).predict(d)
    lg = np.log(np.clip(ps, 1e-6, 1 - 1e-6) / (1 - np.clip(ps, 1e-6, 1 - 1e-6)))
    d['_lg'] = lg.values
    cal = caliper_sd * lg.std()
    t, c = d[d['_mflag'] == 1], d[d['_mflag'] == 0]
    nn = NearestNeighbors(n_neighbors=1).fit(c[['_lg']].values)
    dist, idx = nn.kneighbors(t[['_lg']].values)
    ok = dist[:, 0] <= cal
    mt, mc = t[ok], c.iloc[idx[ok, 0]]
    n1, b1 = len(mt), int(mt[TARGET].sum())
    n0, b0 = len(mc), int(mc[TARGET].sum())
    p1, p0 = b1 / n1, b0 / n0
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    return {'匹配成功': f'{n1:,}/{len(t):,}', '卡钳': round(float(cal), 4),
            '缺失组违约率': p1, '匹配对照组违约率': p0,
            '差异(pp)': (p1 - p0) * 100,
            'CI下(pp)': (p1 - p0 - 1.96 * se) * 100,
            'CI上(pp)': (p1 - p0 + 1.96 * se) * 100}


def _stratified_missing_effect(df, flag):
    """分层检验：缺失—违约差异是否处处同号（符号翻转即 Simpson 式假象）"""
    strata = {
        '年龄': lambda x: pd.cut(x['age'], [-1, 34, 44, 54, 64, 200],
                                labels=['<35', '35-44', '45-54', '55-64', '65+']),
        '信贷账户数': lambda x: pd.cut(x['open_lines'], [-1, 4, 7, 11, 1e9],
                                 labels=['0-4', '5-7', '8-11', '12+']),
        '额度使用率四分位': lambda x: pd.qcut(x['RevolvingUtilizationOfUnsecuredLines'], 4,
                                     labels=['Q1低', 'Q2', 'Q3', 'Q4高'], duplicates='drop'),
        '历史逾期': lambda x: np.where(x[['l30', 'l60', 'l90']].sum(axis=1) > 0, '有逾期', '无逾期'),
    }
    rows = []
    for sname, fn in strata.items():
        dd = df.copy()
        dd['_s'] = fn(dd)
        for s, sub in dd.groupby('_s', observed=True):
            r = _two_by_two(sub, flag)
            if r is None:
                continue
            rows.append({'分层维度': sname, '层': str(s),
                         '缺失N': r['缺失组N'], '缺失违约率%': r['缺失组违约率'] * 100,
                         '完整N': r['完整组N'], '完整违约率%': r['完整组违约率'] * 100,
                         '差异(pp)': r['违约率差(pp)'], 'CI下': r['CI下(pp)'], 'CI上': r['CI上(pp)'],
                         '方向': ('缺失更危险' if r['CI下(pp)'] > 0 else
                                  ('缺失更安全' if r['CI上(pp)'] < 0 else '不显著'))})
    out = pd.DataFrame(rows)
    num = ['缺失违约率%', '完整违约率%', '差异(pp)', 'CI下', 'CI上']
    out[num] = out[num].round(3)
    return out


def _gaming_exposure(df, woe_map, card):
    """
    逐字段计算"隐藏该字段"的获益（正数 = 不填反而加分）。

    激励指数 = 获益人数占比 × 最大获益（单位：分），
    含义是"平均每个申请人通过隐藏该字段能撬动的分数"的量级，越大越容易被套利。
    """
    details, gains = [], {}
    for v in MISSING_POLICY_VARS:
        if v not in woe_map or v not in card['vars'] or not woe_map[v].get('has_na'):
            continue
        spec = woe_map[v]
        pts = {int(k): -card['B'] * card['beta'][v] * float(w) for k, w in spec['woe'].items()}
        codes = _apply_bin_spec(df[v], spec)
        cur = np.array([pts[int(c)] for c in codes])
        miss = pts[spec['n_groups']]
        gain = miss - cur
        gains[v] = gain
        prof = gain > 1e-9
        details.append({
            '变量': v, '中文名': _cn(v),
            '缺失箱分值': round(float(miss), 2),
            '该变量最差档分值': round(float(min(pts.values())), 2),
            '该变量最优档分值': round(float(max(pts.values())), 2),
            '获益人数': int(prof.sum()),
            '获益人数占比': round(float(prof.mean()), 4),
            '最大获益(分)': round(float(gain.max()), 2),
            '平均获益(分)': round(float(np.maximum(gain, 0).mean()), 3),
        })
    det = pd.DataFrame(details)
    if len(det):
        det['激励指数(分)'] = (det['获益人数占比'] * det['最大获益(分)']).round(3)
    return det, gains


def _gaming_scenarios(df, woe_map, card, thr_score):
    """三种填写策略下的通过率、真实违约率与指标变化（证明判别力指标不报警）"""
    y = df[TARGET].astype(float).values
    _, score0 = _predict_pd_score(card, woe_map, df)
    rej0 = score0 < thr_score
    _, gains = _gaming_exposure(df, woe_map, card)
    inc = gains.get('MonthlyIncome', np.zeros(len(df)))
    dep = gains.get('NumberOfDependents', np.zeros(len(df)))
    scen = {
        '基线（如实填写）': np.zeros(len(df)),
        '策略A：有利可图才隐藏（分字段独立决策）': np.maximum(inc, 0) + np.maximum(dep, 0),
        '策略B：一律隐藏两个字段': inc + dep,
    }
    base_auc = None
    rows = []
    for nm, g in scen.items():
        s_new = score0 + g
        rej = s_new < thr_score
        newly = (~rej) & rej0
        pd_new = 1.0 / (1.0 + np.exp(-(card['A'] - s_new) / card['B']))
        m = _auc_ks(y, pd_new)
        if base_auc is None:
            base_auc = m['auc']
        psi, _ = P2.compute_psi(pd.Series(score0), pd.Series(s_new))
        rows.append({
            '情景': nm,
            '平均分数': round(float(s_new.mean()), 2),
            '拒绝率': _pct(rej.mean(), 2),
            'AUC': round(m['auc'], 5),
            'ΔAUC vs 基线': '',
            'KS': round(m['ks'], 5),
            'ΔKS vs 基线': '',
            '分数PSI vs 基线': round(float(psi), 5),
            '平均预测PD': _pct(pd_new.mean(), 3),
            '实际违约率': _pct(y.mean(), 3),
            '新增通过人数': int(newly.sum()),
            '新增通过者真实违约率': _pct(y[newly].mean(), 3) if newly.sum() else '—',
            '原通过组真实违约率': _pct(y[~rej0].mean(), 3) if (~rej0).sum() else '—',
            '违约率倍数': round(float(y[newly].mean() / y[~rej0].mean()), 2) if newly.sum() else '—',
        })
    out = pd.DataFrame(rows)
    out['ΔAUC vs 基线'] = (out['AUC'] - out['AUC'].iloc[0]).round(5).astype(str)
    out['ΔKS vs 基线'] = (out['KS'] - out['KS'].iloc[0]).round(5).astype(str)
    return out


def policy_impact_table(df_train, df_valid, woe_map_observed,
                        policies=None, verbose=False):
    """
    对每种缺失政策**重新拟合并评估**，量化"判别力代价 vs 激励消除"的取舍。

    每种政策都走完整流程：施加政策 → 拟合评分卡 → 训练集 KS 定阈值 →
    内部测试集一次性评估 → 计算博弈暴露与越线人数。
    """
    policies = policies or MISSING_POLICY_CHOICES
    y_tr = df_train[TARGET].astype(float).values
    y_va = df_valid[TARGET].astype(float).values
    rows = []
    for pol in policies:
        wm, _ = apply_missing_policy(woe_map_observed, policy=pol)
        with contextlib.redirect_stdout(io.StringIO()):
            card = fit_scorecard(df_train, wm)
        pd_tr, _ = _predict_pd_score(card, wm, df_train)
        pd_va, sc_va = _predict_pd_score(card, wm, df_valid)
        m_tr = _auc_ks(y_tr, pd_tr)
        m_va = _auc_ks(y_va, pd_va)
        thr = float(card['A'] - card['B'] * np.log(m_tr['cutoff_pd'] / (1 - m_tr['cutoff_pd'])))
        det, gains = _gaming_exposure(df_valid, wm, card)
        inc = gains.get('MonthlyIncome', np.zeros(len(df_valid)))
        dep = gains.get('NumberOfDependents', np.zeros(len(df_valid)))
        gA = np.maximum(inc, 0) + np.maximum(dep, 0)
        rej0 = sc_va < thr
        rej = (sc_va + gA) < thr
        newly = (~rej) & rej0
        rows.append({
            '缺失政策': {'observed': 'observed（现状：按观测 WoE 发分）',
                         'neutral': 'neutral（缺失→中性，不加分不扣分）',
                         'worst': 'worst（缺失→最差档，本方案）'}.get(pol, pol),
            '入选变量数': len(card['vars']),
            'AUC(训练)': round(m_tr['auc'], 5),
            'AUC(内部测试)': round(m_va['auc'], 5),
            'ΔAUC vs observed': '',
            'KS(内部测试)': round(m_va['ks'], 5),
            'ΔKS vs observed': '',
            '分数阈值': round(thr, 1),
            '拒绝率': _pct(rej0.mean(), 2),
            '激励指数合计(分)': round(float(det['激励指数(分)'].sum()), 3) if len(det) else 0.0,
            '最大可获益(分)': round(float(det['最大获益(分)'].sum()), 2) if len(det) else 0.0,
            '越线人数': int(newly.sum()),
            '越线者违约率/通过组': (round(float(y_va[newly].mean() / y_va[~rej0].mean()), 2)
                                    if newly.sum() else 1.00),
        })
    out = pd.DataFrame(rows)
    base_auc = out.loc[0, 'AUC(内部测试)']
    base_ks = out.loc[0, 'KS(内部测试)']
    out['ΔAUC vs observed'] = (out['AUC(内部测试)'] - base_auc).round(5).astype(str)
    out['ΔKS vs observed'] = (out['KS(内部测试)'] - base_ks).round(5).astype(str)
    if verbose:
        print(out.to_string(index=False))
    return out


def audit_missing_policy(df_train, df_valid, woe_map, woe_map_observed, card, eval_res):
    """选项10：缺失策略与博弈审计（把两份诊断脚本并入主流程）"""
    combined = _audit_feats_full(pd.concat([df_train, df_valid], ignore_index=True))
    y_va = df_valid[TARGET].astype(float).values
    flags = [('Income_isna_flag', 'MonthlyIncome 缺失'), ('Dependents_isna_flag', 'NumberOfDependents 缺失')]

    # ── A1 选择性检验 ──
    _hr("A1 选择性检验：缺失更安全是真规律还是构成效应")
    sel_rows = []
    for flag, lab in flags:
        r0 = _two_by_two(combined, flag)
        r1 = _adjusted_missing_or(combined, flag, MISSING_AUDIT_COVARS)
        r2 = _psm_missing_effect(combined, flag, MISSING_AUDIT_COVARS)
        r3 = _adjusted_missing_or(combined, flag, MISSING_AUDIT_COVARS + ['dr_l'])
        sel_rows.append({
            '缺失变量': lab,
            '未调整违约率差(pp)': round(r0['违约率差(pp)'], 3),
            '未调整CI下': round(r0['CI下(pp)'], 3),
            '未调整CI上': round(r0['CI上(pp)'], 3),
            '未调整OR': round(r0['OR(缺失vs完整)'], 4),
            '控制混杂后OR': round(r1['OR(调整后)'], 4),
            '控制后CI下': round(r1['CI下'], 4),
            '控制后CI上': round(r1['CI上'], 4),
            '控制后p值': round(r1['p值'], 4),
            'PSM后差异(pp)': round(r2['差异(pp)'], 3),
            'PSM后CI下': round(r2['CI下(pp)'], 3),
            'PSM后CI上': round(r2['CI上(pp)'], 3),
            '再加DebtRatio后OR': round(r3['OR(调整后)'], 4),
            '再加DebtRatio后p值': round(r3['p值'], 4),
            'PSM匹配成功': r2['匹配成功'],
        })
    sel_df = pd.DataFrame(sel_rows)
    print(sel_df.to_string(index=False))
    inc_row = sel_df.iloc[0]
    print(f"""
  ── 结论 ──
    · 未调整时缺失组违约率低 {abs(inc_row['未调整违约率差(pp)']):.2f} 个百分点（收入），
      但控制人口/信贷史协变量后 OR = {inc_row['控制混杂后OR']}（p = {inc_row['控制后p值']}），
      倾向得分匹配后差异 {inc_row['PSM后差异(pp)']:+.3f}pp、95%CI
      [{inc_row['PSM后CI下']:+.3f}, {inc_row['PSM后CI上']:+.3f}] —— **跨 0**；
    · ⇒ 观测到的"缺失更安全"是**构成效应**（缺失者年龄偏大、额度使用率低、账户少），
      不是缺失本身带来的风险降低；
    · ⚠ 反向操作提示：若把 DebtRatio 一起放进控制变量（它在收入缺失时已不是比率），
      OR 立刻翻正到 {inc_row['再加DebtRatio后OR']}（p = {inc_row['再加DebtRatio后p值']}）——
      这说明"缺失"这枚标签里还混着"同一列在不同人身上含义不同"的伪信号，
      进一步说明不能把观测符号写进卡片。
""")

    # ── A2 数据语义证据 ──
    _hr("A2 缺失机制的数据语义证据：DebtRatio 的分母问题")
    for lab, mask in [('收入缺失', combined['Income_isna_flag'] == 1),
                      ('收入完整', combined['Income_isna_flag'] == 0)]:
        s = combined.loc[mask, 'DebtRatio'].astype(float)
        print(f"  {lab}: n={len(s):,}  中位数={s.median():>10.3f}  p90={s.quantile(.9):>10.3f}  "
              f"最大={s.max():>10.0f}  |=0 {float((s == 0).mean()):.1%}  | >1 {float((s > 1).mean()):.1%}")
    dr_rows = []
    for c in ['age', 'ru_l', 'open_lines', 'DebtRatio', 'MonthlyIncome_fill', 'NumberOfDependents_fill']:
        m = combined['Income_isna_flag'] == 1
        a, b = combined.loc[m, c].astype(float), combined.loc[~m, c].astype(float)
        sp = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        dr_rows.append({'变量': c, '缺失组中位数': round(a.median(), 3),
                        '完整组中位数': round(b.median(), 3),
                        'SMD': round((a.mean() - b.mean()) / sp, 3) if sp > 0 else np.nan})
    dr_df = pd.DataFrame(dr_rows)
    print(dr_df.to_string(index=False))
    print("""
  ── 解读 ──
    · 收入缺失行的 DebtRatio 中位数高达四位数、且几乎全部 >1，
      因为"负債率 = 月债务 / 月收入"的分母缺失 → 该列退化成"月债务金额"；
    · 这意味着 DebtRatio 对两类人含义不同（SMD 极大），
      任何以它为输入的模型（OLS / 分箱 / XGBoost）都会把"记录流程差异"当成风险差异；
    · 处理建议（本次未改动建模流程，仅记录）：把"收入缺失时的 DebtRatio"视为缺失或单独成箱。
""")

    # ── A3 博弈暴露 ──
    _hr("A3 博弈暴露：隐藏字段能拿多少分（当前政策）")
    det_cur, _ = _gaming_exposure(df_valid, woe_map, card)
    det_obs, _ = _gaming_exposure(df_valid, woe_map_observed,
                                  fit_scorecard_silent(df_train, woe_map_observed))
    if len(det_cur):
        print(f"  当前政策（{MISSING_POLICY}）：")
        print(det_cur.to_string(index=False))
    print(f"\n  对照：若按观测 WoE 发分（未采取政策）：")
    print(det_obs.to_string(index=False))
    idx_cur = float(det_cur['激励指数(分)'].sum()) if len(det_cur) else 0.0
    idx_obs = float(det_obs['激励指数(分)'].sum()) if len(det_obs) else 0.0
    print(f"""
  ── 激励指数 ──
    定义：激励指数 = 获益人数占比 × 最大获益（单位：分），
          衡量"平均每个申请人靠隐藏该字段能撬动多少分"。
    观测政策合计 {idx_obs:.3f} 分 → 当前政策合计 {idx_cur:.3f} 分
    {'（已归零：不填不再比填真值更有利）' if idx_cur <= 1e-9 else '（仍为正，需检查政策是否生效）'}
""")

    # ── A4 情景压力测试 ──
    _hr("A4 情景压力测试：理性隐藏下会发生什么（用观测政策卡片演示风险）")
    card_obs = fit_scorecard_silent(df_train, woe_map_observed)
    thr_obs = float(eval_res['thr_score'])
    scen_obs = _gaming_scenarios(df_valid, woe_map_observed, card_obs, thr_obs)
    print("  ① 未采取政策（观测 WoE）：")
    print(scen_obs.to_string(index=False))
    scen_cur = _gaming_scenarios(df_valid, woe_map, card, eval_res['thr_score'])
    print(f"\n  ② 当前政策（{MISSING_POLICY}）：")
    print(scen_cur.to_string(index=False))
    print(f"""
  ── 这两张表的用法 ──
    · ① 用来向业务/评审说明"为什么必须改"：策略A 下拒绝率下降、
      新增通过者的真实违约率是原通过组的
      {scen_obs.loc[1, '违约率倍数']} 倍，而 AUC 只动 {scen_obs.loc[1, 'ΔAUC vs 基线']}、
      KS 动 {scen_obs.loc[1, 'ΔKS vs 基线']}、分数 PSI 仅 {scen_obs.loc[1, '分数PSI vs 基线']}
      —— **判别力与稳定性指标全部不报警**；
    · ② 用来做上线验收：当前政策下"新增通过人数"应为 0、违约率倍数为 1.00，
      即隐藏字段不再产生任何收益（本表的数值变化即为验收标准）。
""")

    # ── A5 政策对比 ──
    _hr("A5 政策对比：判别力代价 vs 激励消除（每种政策都重新拟合并评估）")
    pol_df = policy_impact_table(df_train, df_valid, woe_map_observed)
    print(pol_df.to_string(index=False))
    print("""
  ── 读法 ──
    · 以 observed 为基准，逐行看 ΔAUC / ΔKS 的代价，与"激励指数""越线人数"的收益；
    · 参考代价（本项目实测）：neutral 约 −0.0001 AUC，worst 约 −0.0007 AUC，
      两者都能把激励指数归零；worst 更保守、审计上更易解释（不填按最差档处理）。
""")

    # ── A6 监控指标 ──
    _hr("A6 上线监控指标与告警阈值建议")
    mon_rows = []
    for nm, df in [('建模训练集', df_train), ('内部测试集', df_valid)]:
        mon_rows.append({'样本': nm, 'N': len(df),
                         '收入缺失率%': round(float(df['Income_isna_flag'].mean()) * 100, 3),
                         '受抚养人缺失率%': round(float(df['Dependents_isna_flag'].mean()) * 100, 3),
                         '收入为0率%': round(float(df['Income_is_zero_flag'].mean()) * 100, 3)})
    mon_df = pd.DataFrame(mon_rows)
    print(mon_df.to_string(index=False))
    base_inc = float(df_train['Income_isna_flag'].mean())
    base_dep = float(df_train['Dependents_isna_flag'].mean())
    print(f"""
  建议监控两项指标（按月/按批次计算，与训练期基准比较）：
    ① 缺失率漂移 missing_share
       · 收入基准 {_pct(base_inc, 2)}：绝对上升 > 5 个百分点或相对上升 > 30% 即告警
         （缺失率突然上升通常就是"不填更划算"被利用或渠道变更的先行指标）；
       · 受抚养人基准 {_pct(base_dep, 2)}：该字段缺失本就稀少，一旦 > 5% 立即排查
         （观测政策下 97% 的申请人都能靠隐藏它获益，是被套利的最敏感信号）。
    ② 博弈指数 gaming_index
       · 用当月批次的评分卡逐样本重算"隐藏获益"，取
         gaming_index = 获益人数占比 × 最大获益；正常值应为 0（当前政策下）；
       · 若 new 一批数据上重新训练后 gaming_index > 0，说明又出现了"不填更划算"的字段，
         应在下一次模型评审中把它加入 MISSING_POLICY_VARS。
    ③ 配套动作：缺失率异常时，对该批次做越线复核抽检（新通过者真实违约率 vs 通过组）。
""")

    # ── 落盘 ──
    _save_table(sel_df, 'table_missing_selection_audit.csv')
    _save_table(dr_df, 'table_missing_mechanism.csv')
    _save_table(det_obs, 'table_gaming_exposure_observed.csv')
    _save_table(det_cur, 'table_gaming_exposure_current.csv')
    _save_table(pd.concat([scen_obs.assign(政策='observed'), scen_cur.assign(政策=MISSING_POLICY)],
                          ignore_index=True), 'table_gaming_scenarios.csv')
    _save_table(pol_df, 'table_policy_comparison.csv')
    _save_table(mon_df, 'table_missing_monitor_baseline.csv')

    # ── 可视化：4 面板 ──
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))

    ax = axes[0, 0]
    sub = det_obs.set_index('中文名')
    x = np.arange(len(sub))
    ax.bar(x - 0.2, sub['缺失箱分值'], 0.4, label='缺失箱分值（观测政策）', color='coral',
           alpha=0.85, edgecolor='black')
    ax.bar(x + 0.2, sub['该变量最差档分值'], 0.4, label='该变量最差档分值', color='steelblue',
           alpha=0.85, edgecolor='black')
    for xi, (_, r) in zip(x, sub.iterrows()):
        ax.text(xi - 0.2, r['缺失箱分值'] + 0.15, f"{r['缺失箱分值']:+.2f}", ha='center', fontsize=8)
        ax.text(xi + 0.2, r['该变量最差档分值'] - 0.35, f"{r['该变量最差档分值']:+.2f}",
                ha='center', fontsize=8)
        ax.annotate(f"获益 {r['最大获益(分)']:+.2f} 分\n{r['获益人数占比']:.1%} 的人可获益",
                    (xi, max(r['缺失箱分值'], 0) + 1.2), ha='center', fontsize=8, color='#791F1F')
    ax.axhline(0, color='black', linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(sub.index, fontsize=10)
    ax.set_ylabel('分值')
    ax.set_ylim(min(sub['该变量最差档分值']) - 1.5, max(sub['缺失箱分值']) + 3.2)
    ax.set_title('若不采取措施：缺失箱分值 vs 最差档分值', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    ax = axes[0, 1]
    pol_x = np.arange(len(pol_df))
    ax.bar(pol_x - 0.2, pol_df['AUC(内部测试)'], 0.4, label='AUC（内部测试）',
           color='steelblue', alpha=0.85, edgecolor='black')
    ax.set_ylabel('AUC', color='steelblue')
    ax.set_ylim(pol_df['AUC(内部测试)'].min() - 0.003, pol_df['AUC(内部测试)'].max() + 0.0008)
    for xi, v, d in zip(pol_x, pol_df['AUC(内部测试)'], pol_df['ΔAUC vs observed']):
        ax.text(xi - 0.2, v + 0.0001, f'{v:.5f}\n({d})', ha='center', fontsize=8)
    ax2 = ax.twinx()
    ax2.bar(pol_x + 0.2, pol_df['激励指数合计(分)'], 0.4, label='激励指数（分）',
            color='coral', alpha=0.85, edgecolor='black')
    ax2.set_ylabel('激励指数（分）', color='coral')
    for xi, v in zip(pol_x, pol_df['激励指数合计(分)']):
        ax2.text(xi + 0.2, v + 0.02, f'{v:.2f}', ha='center', fontsize=8)
    ax.set_xticks(pol_x)
    ax.set_xticklabels([s.split('（')[0] for s in pol_df['缺失政策']], fontsize=10)
    ax.set_title('政策对比：判别力代价 vs 激励消除', fontsize=12)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9, loc='lower left')
    ax.grid(True, alpha=0.3, axis='y')

    ax = axes[1, 0]
    strat = _stratified_missing_effect(combined, 'Income_isna_flag')
    age_s = strat[strat['分层维度'] == '年龄'].reset_index(drop=True)
    xs = np.arange(len(age_s))
    colors = ['coral' if v > 0 else 'steelblue' for v in age_s['差异(pp)']]
    ax.bar(xs, age_s['差异(pp)'], color=colors, alpha=0.85, edgecolor='black')
    ax.errorbar(xs, age_s['差异(pp)'],
                yerr=[age_s['差异(pp)'] - age_s['CI下'], age_s['CI上'] - age_s['差异(pp)']],
                fmt='none', ecolor='black', elinewidth=1.2, capsize=4)
    ax.axhline(0, color='black', linewidth=1)
    for xi, v in zip(xs, age_s['差异(pp)']):
        ax.text(xi, v + (0.25 if v > 0 else -0.45), f'{v:+.2f}', ha='center', fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels(age_s['层'], fontsize=10)
    ax.set_ylabel('缺失组 − 完整组 违约率差（百分点）')
    ax.set_title('按年龄分层：负相关在年轻段直接翻正（收入缺失）', fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')

    ax = axes[1, 1]
    se = np.arange(len(scen_obs))
    ax.bar(se - 0.2, [float(str(v).rstrip('%')) for v in scen_obs['拒绝率']], 0.4,
           label='拒绝率 %', color='steelblue', alpha=0.85, edgecolor='black')
    ax.set_ylabel('拒绝率 (%)', color='steelblue')
    ax.set_xticks(se)
    ax.set_xticklabels([s[:14] for s in scen_obs['情景']], fontsize=9)
    ax2 = ax.twinx()
    rates = [0 if v == '—' else float(str(v).rstrip('%')) for v in scen_obs['新增通过者真实违约率']]
    ax2.plot(se + 0.2, rates, 'o-', color='coral', linewidth=2.2, markersize=8,
             label='新增通过者真实违约率 %')
    for xi, v, n in zip(se + 0.2, rates, scen_obs['新增通过人数']):
        ax2.text(xi, v + 0.2, f'{v:.2f}%\n({int(n):,} 人)', ha='center', fontsize=8, color='#993C1D')
    ax2.set_ylabel('违约率 (%)', color='coral')
    ax2.set_ylim(0, max(rates) * 1.45 + 0.5)
    ax.set_title('观测政策下的博弈后果：留空即可越线', fontsize=12)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9, loc='upper left')
    ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('缺失策略与博弈审计（选项 10）', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    _finish_figure(fig, f'{FIG_PREFIX}fig09_missing_policy_audit.png')

    return {'selection': sel_df, 'mechanism': dr_df, 'exposure_observed': det_obs,
            'exposure_current': det_cur, 'scenarios_observed': scen_obs,
            'scenarios_current': scen_cur, 'policy_comparison': pol_df, 'monitor': mon_df,
            'incentive_index_current': idx_cur, 'incentive_index_observed': idx_obs}


def fit_scorecard_silent(df_train, woe_map):
    """静默拟合评分卡（供审计中的政策对比复用：不打印过程，也不弹图窗）"""
    with P2.quiet():
        return fit_scorecard(df_train, woe_map)


# ─────────────────── 主函数 ───────────────────

def main():
    """主函数：交互菜单（各选项之间共享计算结果，按需自动补算前置步骤）"""
    print("\n" + "=" * 60)
    print("   第三部分：计量经济学基线")
    print("   OLS + WOE/IV + 逻辑回归评分卡")
    print("=" * 60)
    print("项目：信用风控双模型框架（XGBoost 预测评分 + 倾向得分加权因果推断）")
    print("数据：output/exploratory analysis/data/ 下的三个建模数据集（第二部分导出）")
    print("输出：output/econometric baseline/ 下的 figs / tables / data")
    print("说明：数据与清洗规则来自第二部分；本部分只做估计、评估与固化，不改动样本。")

    df_train, df_valid, df_test = load_data()
    state = {'train': df_train, 'valid': df_valid, 'test': df_test,
             'woe_map': None, 'woe_map_observed': None, 'bin_summary': None,
             'card': None, 'ols': None, 'eval': None, 'vif': None, 'audit': None}

    def _build_woe(silent=False):
        """
        最优分箱（观测口径）→ 施加缺失政策，两个版本都保留。

        silent=True 用于"被下游选项自动补算"的场景：过程输出与图窗都被静默，
        只留一行进度提示，避免把用户没要的中间过程刷屏。
        """
        print("\n[提示] 尚未完成最优分箱，正在先生成（过程输出已折叠）……")
        with (P2.quiet() if silent else contextlib.nullcontext()):
            obs_map, state['bin_summary'] = _fit_woe_map(df_train)
            state['woe_map_observed'] = obs_map
            state['woe_map'], pol_detail = apply_missing_policy(obs_map, verbose=True)
            _save_table(pol_detail, 'table_missing_policy_detail.csv')
        return state['woe_map'], state['bin_summary']

    def ensure_woe():
        if state['woe_map'] is None:
            _build_woe(silent=True)
        return state['woe_map'], state['bin_summary']

    def ensure_card():
        ensure_woe()
        if state['card'] is None:
            print("\n[提示] 尚未拟合评分卡，正在先生成（过程输出已折叠）……")
            with P2.quiet():
                state['card'] = fit_scorecard(df_train, state['woe_map'])
        return state['card']

    def ensure_eval():
        ensure_card()
        if state['eval'] is None:
            print("\n[提示] 尚未评估评分卡，正在先生成（过程输出已折叠）……")
            with P2.quiet():
                state['eval'] = evaluate_scorecard(state['card'], state['woe_map'],
                                                   df_train, df_valid)
        return state['eval']

    def ensure_audit():
        ensure_eval()
        if state['audit'] is None:
            print("\n[提示] 尚未做缺失策略审计，正在先生成（过程输出已折叠）……")
            with P2.quiet():
                state['audit'] = audit_missing_policy(df_train, df_valid, state['woe_map'],
                                                      state['woe_map_observed'],
                                                      state['card'], state['eval'])
        return state['audit']

    while True:
        print("\n" + "-" * 58)
        print("请选择功能：")
        print("  0 - 数据加载与建模数据集概览")
        print("  1 - 最优分箱（ChiMerge 卡方合并 + 单调性约束，固化切点）")
        print("  2 - 正式 WoE 与 IV 复核（分箱明细 / 单调性 / 稀疏箱检查）")
        print("  3 - 多重共线性检验（VIF：原始尺度 + WoE 尺度）")
        print("  4 - OLS 基线回归（四种设定，含共线性与符号翻转诊断）")
        print("  5 - 逻辑回归评分卡（WoE 输入，系数显著性与符号校验）")
        print("  6 - 评分卡刻度（A/B/PDO）与分数分布")
        print("  7 - 内部测试集一次性评估（AUC / KS / Lift / 校准 / PSI）")
        print("  8 - 导出评分卡对象与预测结果")
        print("  9 - 输出完整结论摘要")
        print(" 10 - 缺失策略与博弈审计（选择效应 / 博弈暴露 / 政策对比 / 监控建议）")
        print("  a - 依次运行全部选项（0→10）")
        print("  q - 退出程序")
        print("-" * 58)

        choice = input("请输入选项 (0-10/a/q): ").strip().lower()

        if choice == '0':
            show_overview(df_train, df_valid, df_test)
        elif choice == '1':
            _build_woe()
        elif choice == '2':
            wm, bs = ensure_woe()
            show_woe_iv(wm, bs)
        elif choice == '3':
            wm, _ = ensure_woe()
            state['vif'] = show_vif(df_train, wm)
        elif choice == '4':
            state['ols'], _ = run_ols(df_train)
        elif choice == '5':
            state['card'] = fit_scorecard(df_train, ensure_woe()[0])
        elif choice == '6':
            show_score_scale(ensure_card(), state['woe_map'], df_train, df_valid)
        elif choice == '7':
            state['eval'] = evaluate_scorecard(ensure_card(), state['woe_map'], df_train, df_valid)
        elif choice == '8':
            export_artifacts(ensure_card(), state['woe_map'], ensure_eval(),
                             df_train, df_valid, df_test, state['woe_map_observed'])
        elif choice == '9':
            if state['ols'] is None:
                print("\n[提示] 尚未运行 OLS 基线，正在先补算（过程输出已折叠）……")
                with P2.quiet():
                    state['ols'], _ = run_ols(df_train)
            if state['vif'] is None:
                print("\n[提示] 尚未做 VIF 检验，正在先补算（过程输出已折叠）……")
                with P2.quiet():
                    state['vif'] = show_vif(df_train, ensure_woe()[0])
            show_summary(ensure_card(), state['woe_map'], state['bin_summary'],
                         ensure_eval(), state['ols'], df_train,
                         vif_woe=state['vif'][1], vif_cmp=state['vif'][2],
                         audit=state['audit'])
        elif choice == '10':
            state['audit'] = audit_missing_policy(df_train, df_valid, ensure_woe()[0],
                                                  state['woe_map_observed'], ensure_card(),
                                                  ensure_eval())
        elif choice == 'a':
            show_overview(df_train, df_valid, df_test)
            _build_woe()
            show_woe_iv(state['woe_map'], state['bin_summary'])
            state['vif'] = show_vif(df_train, state['woe_map'])
            state['ols'], _ = run_ols(df_train)
            state['card'] = fit_scorecard(df_train, state['woe_map'])
            show_score_scale(state['card'], state['woe_map'], df_train, df_valid)
            state['eval'] = evaluate_scorecard(state['card'], state['woe_map'], df_train, df_valid)
            state['audit'] = audit_missing_policy(df_train, df_valid, state['woe_map'],
                                                  state['woe_map_observed'], state['card'],
                                                  state['eval'])
            export_artifacts(state['card'], state['woe_map'], state['eval'],
                             df_train, df_valid, df_test, state['woe_map_observed'])
            show_summary(state['card'], state['woe_map'], state['bin_summary'],
                         state['eval'], state['ols'], df_train,
                         vif_woe=state['vif'][1], vif_cmp=state['vif'][2],
                         audit=state['audit'])
        elif choice == 'q':
            print("\n程序已退出。")
            break
        else:
            print("输入无效，请重新输入 (0-10/a/q)")


if __name__ == "__main__":
    main()
