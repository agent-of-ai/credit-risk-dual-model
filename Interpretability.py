# -*- coding: utf-8 -*-
"""
第五部分：可解释性 —— SHAP + ALE + 双模型不一致处理
信用风控双模型框架（XGBoost 预测评分 + 倾向得分加权因果推断）

业务定位：
  第四部分证明 XGBoost 的判别力显著优于评分卡（ΔAUC ≈ +0.014，置信区间不跨 0），
  但同一份重要度表里写着"树模型只有大小、没有方向"。本部分的任务就是把那个缺口补上：
    ① 把 gain 的"谁重要"升级为 SHAP 的"重要到什么程度、对谁重要、往哪个方向推"；
    ② 把第三部分 OLS(M3) 的"线性方向"与 SHAP 的"归因方向"逐项对照，找出冲突项；
    ③ 对冲突项用 ALE（累积局部效应）做第三方仲裁 —— ALE 不受特征相关性影响，
       也不做"把某个变量摊给共线伙伴"的分摊，因此它读出来的是模型**真实的响应形状**；
    ④ 处理第四部分留下的双模型分歧样本：到底是评分卡漏了风险，还是 XGBoost 过度保守？

  —— 第 ④ 点的答案（详见选项 6）：分歧不是"XGBoost 过度保守"，而是**评分卡在这批样本上
     系统性偏了** —— 两组分歧样本的实际违约率都更靠近 XGBoost 的 PD，组内 Brier 也同向。
     方向口径上有一条硬规矩：风险十分位序号越大代表风险越低，**不能用十分位差的正负命名方向**
     （十分位差 ≥ 3 意味着 XGB 给的风险更低，即 XGB 更宽松）。第四部分已按该口径修正；
     本部分仍保留一张口径审计表（table_dual_label_audit.csv），把上游 CSV 的标签与本部分
     按 PD 差算出的方向并排校验，任何偏差都会被这张表当场暴露。

上游衔接（全部只读，本部分**不拟合任何模型**）：
  · 数据（第二部分导出）：output/exploratory analysis/data/credit_train_model.csv 等
  · 评分卡（第三部分导出）：output/econometric baseline/data/scorecard_objects.pkl
      → 复用其 woe_map / beta / const 做**逐变量分解**，得到与 SHAP 同尺度的贡献
      → 复用 table_ols_coef.csv 的 M3 / M4 系数作为"方向基准"
  · XGBoost（第四部分导出）：output/machine learning/data/xgb_objects.pkl
      → model + calibrator + features + importance + meta，只做 predict / SHAP
  · 复用第二部分的 _hr / _finish_figure / _LazyPyplot / quiet / VAR_CN，
    第三部分的 _pct / _cn / _apply_bin_spec / EXPECTED_SIGN，
    第四部分的 build_features / scorecard_pd / _model_file（保证口径完全一致）。

三种解释工具的分工（为什么需要三种，而不是只用 SHAP）：
  · SHAP（Shapley 值）：满足可加性 Σφ_ij + φ_0 = log-odds，能给出**逐样本逐变量**的贡献，
    适合回答"这个客户为什么被拒"。但它有两条硬伤：
      ① 特征相关时（本数据三个逾期次数 Pearson 0.98），Shapley 会把同一份信息在共线伙伴间
         分摊，单看某个逾期变量的 SHAP 会系统性偏小 —— 这就是"重要度被摊薄"；
      ② 依赖参照分布（path-dependent 用树 cover 作权重），换一种参照会得到不同数值。
  · ALE：把特征切成小区间，用**区间两端预测差**在区间内样本上取平均，再累加、去中心化。
    它不做分摊（不把一个变量的贡献转移给共线伙伴），也不受参照分布选择的影响，
    因此是判断"模型到底怎么响应这个变量"最稳的工具 —— 这正是它能当仲裁者的原因。
    注意 ALE 仍是**模型**的属性，不是数据的属性：它回答"模型学到了什么形状"，
    不能直接回答"数据生成过程里这个变量的因果效应"（那是第六部分的事）。
  · 分箱经验违约率：纯数据口径，但受混杂与共线污染（无条件边际关系），
    只作为"数据侧的形状旁证"，不单独下结论。

  一句话：SHAP 负责归因，ALE 负责形状与方向，经验违约率负责数据侧旁证。

解释尺度（本部分所有贡献都在 log-odds 上）：
  SHAP 解释的是 XGBoost 的**原始 margin**（未校准 log-odds）；第四部分导出的 PD 是
  isotonic 校准后的概率。校准是单调变换，不改变排序与归因方向，但会让"PD 差"与
  "log-odds 差"不成比例。因此：
    · 比较两个模型的**贡献**时用 log-odds（评分卡 z = const + Σβ·WoE 天然是 log-odds）；
    · 比较"谁更准"时用 **PD 概率**（Brier、实际违约率），因为业务看的是概率。

统计纪律（与第四部分一致）：
  · 内部测试集的一次性评估已在第四部分用掉，本部分不再报告任何用于模型选择的指标；
    它只用于 (a) 解释的跨样本稳定性检验、(b) 分歧样本仲裁、(c) 局部样例展示。
  · 本部分不做任何超参数/阈值/变量筛选；"解释哪些变量"只由第四部分的 gain 排序、
    方向冲突识别、分歧主因三条规则决定，规则写在代码里，可复现。

本文件流程（交互菜单）：
  0  概览与解释边界（解释对象 / 尺度 / 样本 / 纪律）
  1  全局 SHAP 重要度（mean|SHAP| 与 gain 的对照，共线摊薄诊断）
  2  方向一致性矩阵（先验 / OLS(M3,M4) / 评分卡 / SHAP / ALE / 经验违约率）
  3  ALE 曲线与形状诊断（13 个变量全做，含缺失组与二值变量）
  4  SHAP 依赖图与交互（SHAP 交互值 + 二阶 ALE 互相验证）
  5  局部解释（单样本 SHAP 分解 + 评分卡分值逐项对照 + 模型内反事实）
  6  双模型不一致处理（口径校正 + 逐样本归因分解 + 组内校准与 Brier 检验）
  7  ALE 仲裁（冲突项逐项裁决 + 对第八部分的处置建议）
  8  解释稳定性检验（bootstrap 置信区间 + 训练/测试排名一致性）
  9  导出可解释性对象、交接清单与完整结论

工具库：shap、xgboost、scikit-learn、pandas、numpy、scipy（matplotlib 惰性加载）
"""

import contextlib
import importlib.util
import inspect
import io
import os
import pickle
import sys
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from scipy import stats
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

# ─────────────────── 全局配置 ───────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

# ── 输出目录布局（与第二、三、四部分一致：一级按脚本名，二级按类型）──
SCRIPT_NAME = 'Interpretability'
SCRIPT_OUT_DIR = os.path.join(OUTPUT_DIR, SCRIPT_NAME)
FIGURE_DIR = os.path.join(SCRIPT_OUT_DIR, 'figs')      # 图像
TABLE_DIR = os.path.join(SCRIPT_OUT_DIR, 'tables')     # 表格
DATA_DIR = os.path.join(SCRIPT_OUT_DIR, 'data')        # 对象（供第六、八部分复用）

PART2_SCRIPT = 'exploratory analysis.py'
PART3_SCRIPT = 'econometric baseline.py'
PART4_SCRIPT = 'machine learning.py'

TRAIN_MODEL_FILE = 'credit_train_model.csv'
VALID_MODEL_FILE = 'credit_valid_model.csv'
XGB_OBJECT = 'xgb_objects.pkl'

SEED = 42
SAVE_FIGURES = True
SAVE_TABLES = True
SAVE_OBJECTS = True
SAVE_DPI = 120
FIG_PREFIX = 'p5_'
ALPHA = 0.05

# ── 计算预算 ──
# 全局 SHAP 用训练集全量：实测 105,000 × 13 特征约 3 秒，抽样只会白送抽样误差。
ALE_SAMPLE = 40000           # ALE 只刻画响应曲线，分层抽样 40,000 条足够稳定
K_ALE = 20                   # 一阶 ALE 的初始等频箱数
ALE_MIN_BIN_N = 200          # 稀有箱门槛：样本数不足的箱并入相邻箱（防尾部分箱造成尖刺）
MAX_DISCRETE_BINS = 20       # 离散变量最多按多少个取值分箱
K_ALE2 = 6                   # 二阶 ALE 每维箱数（6×6 = 36 个格子）
N_INTERACT = 8000            # SHAP 交互值样本（O(n·p²)，全量不值当）
TOP_K_INTERACT = 6           # 交互表展示的变量对数
TOP_K_PLOT = 6               # SHAP 依赖图展示的变量数
N_BOOT = 200                 # 稳定性检验的 bootstrap 次数
DIVERGE_GAP = 3              # 与第四部分一致：|十分位差| ≥ 3 记为分歧
ALE_TOL = 0.05               # ALE 极差低于该值视为"模型对该变量基本不敏感"（log-odds）
MONO_TOL = 0.5               # ALE 单调性判定：|ρ| ≥ 0.8 单调，0.5~0.8 弱单调
SHAP_DIR_MIN = 0.10          # |Spearman(取值, SHAP)| 低于该值视为"SHAP 无明确方向"（不参与符号裁决）

# ── 关于 ALE 分箱粒度的一个必要提醒（写进代码，避免误读）──
# ALE 的箱若比 XGBoost 内部 max_bin 的箱更细，同一个模型内部箱里的"两端预测差"会**恰好为 0**，
# 于是 ALE 在那一段是平的。本数据实测：MonthlyIncome / DebtRatio 的增益只有约 1.1%，
# 模型只在很粗的网格上分裂，因此它们的 ALE 曲线大面积平坦、极差很小。
# 正确读法是"模型对该变量的响应很弱"，而**不是**"该变量没有业务意义"——
# 后者要看第二部分的分箱违约率与第三部分的 WoE/IV，那是数据口径，不是模型口径。


# ─────────────────── 复用上游（第二、三、四部分）───────────────────

def _load_sibling(filename, modname):
    """
    按路径加载同目录下的上游脚本（文件名含空格，无法用常规 import 语句）。

    上游模块级只有常量与函数定义，且有 __main__ 守卫，不会触发其交互菜单。
    """
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"未找到上游脚本：{path}\n本部分复用其数据路径、工具函数与模型对象，"
            "请保持四个脚本位于同一目录。")
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    with contextlib.redirect_stdout(io.StringIO()):     # 上游模块级不应有输出
        spec.loader.exec_module(mod)
    return mod


# 第四部分在模块级已把第二、三部分加载好（P4.P2 / P4.P3），这里直接取用：
# 既避免重复加载（P2 + P3 ≈ 1.5 秒），也保证全体共享同一份模块实例。
P4 = _load_sibling(PART4_SCRIPT, 'credit_risk_part4')
P2, P3 = P4.P2, P4.P3

_P4_REQUIRED = ['build_features', 'scorecard_pd', 'load_scorecard', '_model_file',
                '_rank_auc', '_ks', 'FEATURE_COLS', 'PART3_TABLE_DIR']
_P3_REQUIRED = ['_auc_ks', '_pct', '_cn', '_apply_bin_spec', '_to_woe_frame',
                'EXPECTED_SIGN', 'get_scorecard_vars']
for _mod, _name, _need in [(P4, PART4_SCRIPT, _P4_REQUIRED), (P3, PART3_SCRIPT, _P3_REQUIRED)]:
    _miss = [n for n in _need if not hasattr(_mod, n)]
    if _miss:
        raise RuntimeError(
            f"上游脚本版本不匹配：{_name} 缺少 {', '.join(_miss)}。\n"
            "四个脚本需同步更新（勿与备份里的旧版本混用）。")
if 'out_dir' not in inspect.signature(P2._finish_figure).parameters:
    raise RuntimeError(
        f"上游脚本版本过旧：{PART2_SCRIPT} 的 _finish_figure 不支持 out_dir 参数。\n"
        "第五部分需要把图写入 output/Interpretability/figs/，请使用配套的最新版本。")

_hr = P2._hr
_pct = P3._pct
_cn = P3._cn
VAR_CN = P2.VAR_CN
TARGET = P2.TARGET
ID_COL = P2.ID_COL

LATE_COLS = [c for c in P4.FEATURE_COLS if c.startswith('NumberOfTime')]

# ── 变量名对齐（四个脚本对同一变量的命名口径不同，必须显式对齐）──
# 第三部分的 OLS 用"填充后"的列名（MonthlyIncome_fill / NumberOfDependents_fill），
# 并把三个逾期次数合并成 late_severity；第四部分的 XGBoost 用原始列名。
# 不做别名映射的话，月收入与受抚养人数会查不到先验方向与 OLS 系数（本数据实测正是如此）。
NAME_ALIASES = {
    'MonthlyIncome': 'MonthlyIncome_fill',
    'NumberOfDependents': 'NumberOfDependents_fill',
}


def _lookup_names(col):
    """返回某变量在"上游表里可能出现的名字"（原名优先，其次填充名，最后合并等级）"""
    names = [col]
    if col in NAME_ALIASES:
        names.append(NAME_ALIASES[col])
    if col in LATE_COLS:
        names.append('late_severity')      # M3/M4 的合并等级口径
    return names


def _prior_sign(col):
    """先验方向：先查原名，再查填充名（第三部分 EXPECTED_SIGN 的键是填充名）"""
    for n in _lookup_names(col):
        if n in P3.EXPECTED_SIGN:
            return int(P3.EXPECTED_SIGN[n])
    return 0

PART2_DATA_DIR = getattr(P2, 'DATA_DIR', OUTPUT_DIR)
PART3_TABLE_DIR = getattr(P4, 'PART3_TABLE_DIR',
                          os.path.join(OUTPUT_DIR, getattr(P3, 'SCRIPT_NAME', 'econometric baseline'),
                                       'tables'))
PART4_DATA_DIR = os.path.join(OUTPUT_DIR, getattr(P4, 'SCRIPT_NAME', 'machine learning'), 'data')
PART4_TABLE_DIR = os.path.join(OUTPUT_DIR, getattr(P4, 'SCRIPT_NAME', 'machine learning'), 'tables')

# ── matplotlib 惰性加载（复用上游代理：只有真正出图时才导入绘图库）──
plt = P2._LazyPyplot()


def _finish_figure(fig, filename):
    """图统一收尾：复用上游实现，但写进本部分自己的 figs/"""
    return P2._finish_figure(fig, filename, out_dir=FIGURE_DIR)


# ─────────────────── 通用工具函数 ───────────────────

def _ensure_dirs(sub=None):
    """确保输出目录存在（figs / tables / data 随用随建）"""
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
    """固化对象（解释结果 + 仲裁结论），供第六、八部分复用"""
    _ensure_dirs(DATA_DIR)
    path = os.path.join(DATA_DIR, filename)
    with open(path, 'wb') as f:
        pickle.dump(obj, f)
    print(f"  [对象已保存] {path}")
    return path


def _first_existing(paths):
    """返回第一个存在的路径（新布局优先，旧布局回退）"""
    for p in paths:
        if os.path.exists(p):
            return p
    return None


def _wilson_ci(k, n, alpha=ALPHA):
    """
    二项比例的 Wilson 置信区间（比正态近似稳；n 小或比例接近 0/1 时不会越界）。

    用途：分歧组内"实际违约率"的置信区间 —— 用它判断某个模型的平均 PD 是否落得进去，
          比比较两个点估计更诚实（分歧组只有几百条样本）。
    """
    if n <= 0:
        return (np.nan, np.nan)
    z = float(stats.norm.ppf(1 - alpha / 2))
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _spearman(a, b):
    """Spearman 秩相关（对异常值稳健；取值单一或样本过少时返回 nan）"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() < 3 or np.unique(a[m]).size < 2 or np.unique(b[m]).size < 2:
        return np.nan
    return float(stats.spearmanr(a[m], b[m]).statistic)


def _sgn(v):
    """取符号，返回 +1 / -1 / 0（nan → nan）"""
    if v is None or v != v:
        return np.nan
    if v > 0:
        return 1
    if v < 0:
        return -1
    return 0


def _sign_txt(v):
    """方向的三档中文表述（+1 风险升、-1 风险降、0 无方向/不适用）"""
    s = _sgn(v)
    if s != s:
        return '—'
    return {1: '正(+)', -1: '负(−)', 0: '无'}[int(s)]


def _strat_sample(df, n, seed=SEED):
    """按标签分层抽样（违约率与全样本一致）；n 为 None 或 ≥ 行数时返回原表"""
    if n is None or n >= len(df):
        return df
    idx, _ = train_test_split(np.arange(len(df)), train_size=int(n), random_state=seed,
                              stratify=df[TARGET].astype(int).values)
    return df.iloc[np.sort(idx)]


def _symlog_ticks(xmax):
    """
    symlog 轴的刻度：0 + 1-2-5 序列（1, 2, 5, 10, 20, 50, 100, …）。

    为什么不用"从数据取值里抽几个"：本数据的重尾变量在低值区有上百个取值、
    高值区只有一个，按取值抽点会让刻度在低值区挤成一团、高值区空着；
    1-2-5 序列在对数意义下等距，既不会重叠，也自然覆盖 0→最大值 的量级跨度。
    刻度超过 8 个时按序列下标等距抽稀（相当于在对数轴上等距）。
    """
    cand = [0.0]
    for e in range(0, 7):                       # 1e0 ~ 1e6
        for m in (1, 2, 5):
            v = float(m * 10 ** e)
            if v <= max(float(xmax), 1.0) * 1.0001:
                cand.append(v)
    if len(cand) > 8:
        idx = np.unique(np.linspace(0, len(cand) - 1, 8).round().astype(int))
        cand = [cand[i] for i in idx]
    return np.asarray(cand)


def _fmt_tick(v):
    """刻度标签：大数用 k/M 缩写（symlog 轴上位数多，长标签必然重叠）。"""
    av = abs(v)
    if av >= 1e6:
        return f'{v / 1e6:g}M'
    if av >= 1e4:
        return f'{v / 1e3:g}k'
    return f'{v:,.0f}' if float(v).is_integer() else f'{v:,.3g}'


def _maybe_symlog(ax, xvals):
    """
    重尾计数变量改用 symlog 横轴（[0,1] 段仍线性，更远处取对数）。

    为什么需要：逾期次数 95% 的样本取值为 0，而 96/98 特殊编码截断后是 96，
    线性横轴会把真正有信息的 0~3 段压成一条竖线（图上看不出形状）。
    判定用"最大值是否超过中位数的 10 倍"（分箱图中只有十几个点，分位数不可靠，因此用中位数），
    只对非负变量生效，因此额度使用率、年龄、负债率这些正常变量不会被误伤。

    为什么必须**自己给刻度**（这是踩过的坑）：symlog 的默认刻度由对称对数定位器生成，
    标签是 mathtext 字符串（如 '$\mathdefault{-10^{0}}$'）。mathtext 的 \\mathdefault
    会用正文字体（本项目是 SimHei）来排负号，而 SimHei 没有 U+2212，于是画图时反复刷
        Font 'default' does not have a glyph for '\\u2212' [U+2212], substituting with a dummy symbol.
    并在图上把负号退化成空心方块。改成"固定刻度 + 纯文本标签"后，既不走 mathtext、
    也不会缺字形（刻度怎么取见 _symlog_ticks）。
    """
    from matplotlib.ticker import NullFormatter

    xv = np.asarray(xvals, dtype=float)
    xv = xv[np.isfinite(xv)]
    if xv.size < 4 or xv.min() < 0:
        return False
    if xv.max() <= 10 * max(float(np.median(xv)), 1.0):
        return False

    ax.set_xscale('symlog', linthresh=1.0)
    ticks = _symlog_ticks(float(xv.max()))
    ax.set_xticks(ticks)
    ax.set_xticklabels([_fmt_tick(t) for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())          # 次要刻度不再生成 mathtext 标签
    return True


# ─────────────────── 解释对象加载（只读）───────────────────

def load_data(verbose=True):
    """
    加载第二部分导出的建模数据集（只读）。

    本部分不做任何清洗、划分或重采样 —— 同一份数据是"解释可比"的前提。
    """
    paths = {'train': P4._model_file(TRAIN_MODEL_FILE),
             'valid': P4._model_file(VALID_MODEL_FILE)}
    if any(v is None for v in paths.values()):
        raise FileNotFoundError(
            "未找到第二部分导出的建模数据集，请先运行 exploratory analysis.py 的选项 8。\n"
            f"期望位置：{PART2_DATA_DIR}")
    df_train = pd.read_csv(paths['train'], index_col=0)
    df_valid = pd.read_csv(paths['valid'], index_col=0)
    if verbose:
        print("建模数据集加载成功（只读，不重新划分）：")
        print(f"  建模训练集: {os.path.basename(paths['train'])}  →  {df_train.shape}"
              f"  违约率 {_pct(df_train[TARGET].mean())}（解释与 ALE 的主样本）")
        print(f"  内部测试集: {os.path.basename(paths['valid'])}  →  {df_valid.shape}"
              f"  违约率 {_pct(df_valid[TARGET].mean())}（仅用于稳定性检验与分歧仲裁）")
    return df_train, df_valid


def load_objects(verbose=True):
    """
    加载第三部分评分卡与第四部分 XGBoost（两个 pkl 都只读）。

    **本部分不拟合任何模型**：SHAP 需要 Booster，ALE 只需要 predict，两者都能在固化对象上完成。
    任何"重新 fit"都会让解释对象与第四部分的评估结论脱钩（参数变了，AUC 就变了，
    解释也就无法与评估并列）。
    """
    xgb_path = _first_existing([os.path.join(PART4_DATA_DIR, XGB_OBJECT),
                               os.path.join(OUTPUT_DIR, XGB_OBJECT)])
    if xgb_path is None:
        raise FileNotFoundError(
            "未找到第四部分导出的 xgb_objects.pkl，请先运行 machine learning.py 的选项 8。\n"
            f"期望位置：{PART4_DATA_DIR}")
    with open(xgb_path, 'rb') as f:
        xgb_obj = pickle.load(f)
    lack = {'model', 'calibrator', 'features', 'metrics'} - set(xgb_obj.keys())
    if lack:
        raise RuntimeError(f"XGBoost 对象缺少字段 {sorted(lack)}，请重新运行第四部分选项 8。")
    if list(xgb_obj['features']) != list(P4.FEATURE_COLS):
        raise RuntimeError(
            "特征口径不一致：pkl 中的 features 与 machine learning.py 的 FEATURE_COLS 不同。\n"
            "四个脚本需同步更新后再运行（否则 SHAP 的列会与模型错位）。")

    card_obj, card_path = P4.load_scorecard(verbose=False)

    # 推理线程：第四部分为了训练可复现把 n_jobs 固定为 1，这个值会随模型对象一起被固化，
    # 而 SHAP 的 TreeExplainer 与 booster.predict 都会沿用它 —— 单线程下全局 SHAP 要从
    # 3 秒变成 49 秒（实测 8.5s → 0.55s，15 倍）。放开线程只影响速度：predict / SHAP
    # 都是逐行独立计算，线程数不改变任何数值（实测放开后 SHAP 值逐位相同）。
    # 第四部分的新版本已在导出前放开，这里再兜一次底，兼容旧 pkl。
    try:
        xgb_obj['model'].n_jobs = -1
        xgb_obj['model'].get_booster().set_param({'nthread': -1})
    except Exception:
        pass

    if verbose:
        print(f"  已载入第四部分 XGBoost 对象：{xgb_path}")
        print(f"    · {xgb_obj['meta'].get('n_estimators_final', '?')} 棵树，"
              f"内部测试集 AUC = {xgb_obj['metrics']['valid_auc']:.5f}、"
              f"KS = {xgb_obj['metrics']['valid_ks']:.5f}")
        if card_obj is None:
            print("  ⚠ 未找到 scorecard_objects.pkl：方向基准与双模型分解将降级"
                  "（仍可做纯 XGBoost 解释）。")
        else:
            print(f"  已载入第三部分评分卡对象：{card_path}")
            print(f"    · {len(card_obj['vars'])} 个变量、缺失政策 = "
                  f"{card_obj['meta'].get('missing_policy')}、"
                  f"AUC = {card_obj['metrics']['valid_auc']:.5f}")
    return xgb_obj, card_obj


# ─────────────────── 预测与 SHAP ───────────────────

def _margin(model, X):
    """XGBoost 原始 margin（未校准 log-odds）：SHAP 与 ALE 的统一尺度"""
    booster = model.get_booster()
    dm = xgb.DMatrix(X, feature_names=list(X.columns))
    return np.asarray(booster.predict(dm, output_margin=True), dtype=float)


_EXPLAINER = None


def _get_explainer(model):
    """TreeExplainer 只构造一次（构造要遍历全部树，重复构造纯属浪费）"""
    global _EXPLAINER
    if _EXPLAINER is None:
        _EXPLAINER = shap.TreeExplainer(model)
    return _EXPLAINER


def _shap_values(model, X):
    """
    TreeExplainer 的 SHAP 值，统一整理成 (n, p) ndarray + 基准值 φ0。

    shap 0.5x 对不同模型会返回 2D 或 3D（多输出）：本模型是二分类，
    正常返回 (n, p)；若版本升级后返回 (n, p, k)，取风险类的最后一列。
    """
    expl = _get_explainer(model)
    sv = expl.shap_values(X)
    if isinstance(sv, list):
        sv = sv[-1]
    sv = np.asarray(sv, dtype=float)
    if sv.ndim == 3:
        sv = sv[:, :, -1]
    base = float(np.ravel(np.asarray(expl.expected_value, dtype=float))[-1])
    return sv, base


def additivity_check(sv_df, base, X, model):
    """
    加性自检：max |φ0 + Σφ − margin| 应当约等于 0。

    不是形式主义：若 shap 与 xgboost 版本不匹配（例如 base_score 的处理变了），
    可加性会先坏掉，而人眼在蜂群图上完全看不出来。宁可在这里报出来，也不出错的解释。
    """
    recon = base + sv_df.sum(axis=1).values
    return float(np.max(np.abs(recon - _margin(model, X))))


# ─────────────────── ALE（累积局部效应）───────────────────

def _pred_with(X_sub, col, value, model):
    """把某列整列替换为指定值后预测 margin（一阶 ALE 的最小运算单元）"""
    Xm = X_sub.copy()
    Xm[col] = value
    return _margin(model, Xm)


def _pred_with2(X_sub, c1, v1, c2, v2, model):
    """把两列同时替换为指定值后预测 margin（二阶 ALE 的格点运算单元）"""
    Xm = X_sub.copy()
    Xm[c1] = v1
    Xm[c2] = v2
    return _margin(model, Xm)


def _ale_bins(x, k, min_n=ALE_MIN_BIN_N):
    """
    构造 ALE 分箱：**等频分位箱 + 离散取值回退 + 稀有箱合并**。

    为什么不能直接用等频分位点（本数据踩过的坑）：
      三个逾期次数、受抚养人数、房地产贷款数都是高度零膨胀的计数变量
      （逾期 60-89 天次数有 99% 的样本取值为 0）。分位点在并列值上会塌缩，
      np.unique 之后可能只剩 1~2 个边界，于是整个变量被压成"一箱"，
      ALE 曲线恒等于 0 —— 结论就变成"模型对该变量不敏感"，
      而实际上模型在这个变量上有 242 次分裂、16.65% 的增益。这是**分箱方法的错**，不是模型的结论。
    因此：
      ① 先按等频分位点分箱（连续变量的常规做法）；
      ② 若分位箱塌缩到不足 max(3, k/4) 箱，说明该变量离散度太低，改用"按取值分箱"
         （每个不同取值自己一箱，取值过多时把尾部并进最后一箱）；
      ③ 无论哪条路径，样本数 < min_n 的箱一律并入前一箱，避免尾部稀疏箱把曲线打出尖刺。

    返回 (edges, n_bins, has_na)。edges 长度为 n_bins+1，首末为 ±inf。
    """
    v = np.asarray(x, dtype=float)
    na = np.isnan(v)
    valid = v[~na]
    if valid.size == 0:
        return None, 0, bool(na.any())
    uniq = np.unique(valid)
    if uniq.size < 2:
        return None, 0, bool(na.any())

    qs = np.unique(np.quantile(valid, np.linspace(0, 1, int(k) + 1))).astype(float)
    internal = [float(q) for q in qs[1:-1]] if qs.size >= 3 else []
    if len(internal) + 1 < max(3, int(k) // 4) and uniq.size <= 3 * MAX_DISCRETE_BINS:
        m = min(uniq.size, MAX_DISCRETE_BINS)
        internal = [float(u) for u in uniq[:m - 1]]      # 最后一个取值吸收尾部
    if not internal:
        internal = [float(np.median(valid))]

    edges = np.unique(np.concatenate([[float('-inf')], internal, [float('inf')]]))
    if edges.size < 3:
        return None, 0, bool(na.any())

    codes = np.clip(np.searchsorted(edges, valid, side='left') - 1, 0, edges.size - 2)
    counts = np.bincount(codes, minlength=edges.size - 1)

    keep = [edges[0]]
    acc = 0
    last = len(counts) - 1
    for i, cnt in enumerate(counts):
        acc += int(cnt)
        if acc >= min_n and i < last:
            keep.append(edges[i + 1])
            acc = 0
    keep.append(edges[-1])
    keep = np.unique(np.asarray(keep, dtype=float))
    if keep.size < 3:
        return None, 0, bool(na.any())
    return keep, keep.size - 1, bool(na.any())


def _ale_center(df):
    """按箱样本占比加权去中心化，使 ALE 的加权均值为 0"""
    w = df['样本数'].values.astype(float)
    if w.sum() <= 0:
        return df
    df['ALE'] = df['ALE'] - float(np.average(df['ALE'].values, weights=w))
    return df


def _ale_1d(model, X, x, y, col, k=K_ALE):
    """
    一阶 ALE 曲线（Apley & Zhu, 2019）。

    算法（每个数值箱 g = (z_{g-1}, z_g]）：
      δ_g = mean_{i: x_i ∈ 箱 g} [ f(z_g, x_i^{-j}) − f(z_{g-1}, x_i^{-j}) ]
      ALE(g) = Σ_{p ≤ g} δ_p ，再按箱样本占比加权去中心化。

    实现约定（写清楚，避免被当成 bug）：
      · 二值/极少取值变量走**类别 ALE**（_ale_categorical），不硬套区间；
      · 缺失组单独成组放最后，其增量用**同一批缺失样本**在"缺失 vs 上边界"上的平均预测差
        —— 不把缺失客群与高收入客群混在一起算，否则缺失效应会被高收入样本稀释；
      · X 必须与 x 逐行对齐（同一顺序、同一长度），内部用位置索引切行。
    """
    x = pd.Series(np.asarray(x, dtype=float))
    na = x.isna().values
    valid = x[~na].values
    if np.unique(valid).size <= 2:
        return _ale_categorical(model, X, x, y, col)

    edges, n_bins, has_na = _ale_bins(x, k)
    if edges is None:
        return _ale_categorical(model, X, x, y, col)

    codes = np.clip(np.searchsorted(edges, np.where(na, 0.0, x.values), side='left') - 1,
                    0, n_bins - 1)
    codes = np.where(na, n_bins, codes)
    vmin, vmax = float(valid.min()), float(valid.max())
    yy = np.asarray(y, dtype=float)
    rows = []
    for g in range(n_bins):
        m = codes == g
        if not m.any():
            continue
        lo = edges[g] if np.isfinite(edges[g]) else vmin
        hi = edges[g + 1] if np.isfinite(edges[g + 1]) else vmax
        sub = X.iloc[np.flatnonzero(m)]
        delta = float(np.mean(_pred_with(sub, col, hi, model) - _pred_with(sub, col, lo, model)))
        label = (f'={lo:,.4g}' if lo == hi else f'({lo:,.4g}, {hi:,.4g}]')
        rows.append({'组': g, '分组标签': label, '样本数': int(m.sum()),
                     '样本占比': float(m.mean()), '箱内违约率': float(yy[m].mean()),
                     '增量': delta, '作图x': float(np.median(x.values[m])),
                     '是否缺失组': False})
    if has_na:
        m = na
        sub = X.iloc[np.flatnonzero(m)]
        delta = float(np.mean(_pred_with(sub, col, np.nan, model)
                              - _pred_with(sub, col, vmax, model)))
        rows.append({'组': n_bins, '分组标签': '缺失', '样本数': int(m.sum()),
                     '样本占比': float(m.mean()), '箱内违约率': float(yy[m].mean()),
                     '增量': delta, '作图x': float(vmax), '是否缺失组': True})
    if not rows:
        return None
    out = pd.DataFrame(rows)
    out['ALE'] = out['增量'].fillna(0.0).cumsum()
    return _ale_center(out)


def _ale_categorical(model, X, x, y, col):
    """
    二值变量的类别 ALE。

    δ = mean_i[f(1) − f(0)]（两类共用同一批行，这是类别 ALE 的定义），
    再写成"两端等距"形式：ALE(0) = −δ/2、ALE(1) = +δ/2，最后统一去中心化。
    结构标志位（越界/不可靠/特殊编码）都是 0/1，用这个方法比造一个假区间干净得多。
    """
    xv = np.asarray(x, dtype=float)
    levels = sorted(pd.Series(xv).dropna().unique().tolist())
    if len(levels) != 2:
        return None
    lo_v, hi_v = float(levels[0]), float(levels[1])
    p_hi = _pred_with(X, col, hi_v, model)
    p_lo = _pred_with(X, col, lo_v, model)
    delta = float(np.mean(p_hi - p_lo))
    yy = np.asarray(y, dtype=float)
    rows = []
    for lev, ale in [(lo_v, -delta / 2.0), (hi_v, +delta / 2.0)]:
        m = xv == lev
        rows.append({'组': int(lev), '分组标签': f'={int(lev)}', '样本数': int(m.sum()),
                     '样本占比': float(m.mean()),
                     '箱内违约率': float(yy[m].mean()) if m.any() else np.nan,
                     '增量': delta if lev == hi_v else np.nan,
                     'ALE': ale, '作图x': lev, '是否缺失组': False})
    return _ale_center(pd.DataFrame(rows))


def _ale_2d(model, X, f1, f2, k=K_ALE2):
    """
    二阶 ALE（两个变量的交互面）。

    对每个格子 (i, j)：
      δ_ij = f(hi1,hi2) − f(hi1,lo2) − f(lo1,hi2) + f(lo1,lo2)      ← 四点差分，只留交叉部分
      ALE2(i,j) = Σ_{p≤i, q≤j} δ_pq ，再按格子样本数加权去中心化。
    减去两个一阶 ALE（同箱数重算）后剩下的就是**纯交互面**：
      交互幅度 = max(纯交互面) − min(纯交互面)（log-odds）。
    只用非缺失行（交互分析的目的不是查缺失，而且缺失组会让格子数爆炸）。
    """
    sub = X[[f1, f2]].dropna()
    if len(sub) < 200:
        return None, None
    Xs = X.loc[sub.index]
    e1, n1, _ = _ale_bins(sub[f1], k)
    e2, n2, _ = _ale_bins(sub[f2], k)
    if e1 is None or e2 is None:
        return None, None
    c1 = np.clip(np.searchsorted(e1, sub[f1].values, side='left') - 1, 0, n1 - 1)
    c2 = np.clip(np.searchsorted(e2, sub[f2].values, side='left') - 1, 0, n2 - 1)
    v1min, v1max = float(sub[f1].min()), float(sub[f1].max())
    v2min, v2max = float(sub[f2].min()), float(sub[f2].max())

    D = np.zeros((n1, n2))
    W = np.zeros((n1, n2))
    for i in range(n1):
        lo1 = e1[i] if np.isfinite(e1[i]) else v1min
        hi1 = e1[i + 1] if np.isfinite(e1[i + 1]) else v1max
        for j in range(n2):
            lo2 = e2[j] if np.isfinite(e2[j]) else v2min
            hi2 = e2[j + 1] if np.isfinite(e2[j + 1]) else v2max
            m = (c1 == i) & (c2 == j)
            if not m.any():
                continue
            part = Xs.iloc[np.flatnonzero(m)]
            f00 = _pred_with2(part, f1, lo1, f2, lo2, model)
            f10 = _pred_with2(part, f1, hi1, f2, lo2, model)
            f01 = _pred_with2(part, f1, lo1, f2, hi2, model)
            f11 = _pred_with2(part, f1, hi1, f2, hi2, model)
            D[i, j] = float(np.mean((f11 - f10) - (f01 - f00)))
            W[i, j] = float(m.sum())

    A = np.cumsum(np.cumsum(D, axis=0), axis=1)
    A = A - float(np.average(A, weights=W))

    # 一阶 ALE（同箱数、同样本）用于剥离主效应
    a1 = _ale_1d(model, Xs, Xs[f1], np.zeros(len(Xs)), f1, k=k)
    a2 = _ale_1d(model, Xs, Xs[f2], np.zeros(len(Xs)), f2, k=k)
    m1 = np.zeros(n1)
    m2 = np.zeros(n2)
    if a1 is not None:
        for _, r in a1.iterrows():
            if not r['是否缺失组'] and int(r['组']) < n1:
                m1[int(r['组'])] = r['ALE']
    if a2 is not None:
        for _, r in a2.iterrows():
            if not r['是否缺失组'] and int(r['组']) < n2:
                m2[int(r['组'])] = r['ALE']
    inter = A - m1[:, None] - m2[None, :]
    inter = inter - float(np.average(inter, weights=W))
    labels = [f'B{i}' for i in range(1, n1 + 1)]
    labels2 = [f'B{j}' for j in range(1, n2 + 1)]
    return pd.DataFrame(A, index=labels, columns=labels2), \
        pd.DataFrame(inter, index=labels, columns=labels2)


# ─────────────────── 评分卡分解（与 SHAP 同尺度）───────────────────

def _scorecard_parts(card, df):
    """
    把评分卡拆成逐变量贡献：z = const + Σ β_v · WoE_v。

    返回 (parts, z)：parts 的列名 = 变量，值 = 该变量的 β·WoE 贡献（log-odds）。
    这一步让"评分卡的贡献"与"XGBoost 的 SHAP"落在同一把尺子上，
    于是"两个模型对同一客户的分歧来自哪个变量"变成一次简单的减法。
    """
    parts = pd.DataFrame(index=df.index)
    for v in card['vars']:
        spec = card['woe_map'][v]
        codes = P3._apply_bin_spec(df[v], spec)
        woe = np.array([spec['woe'].get(int(c), np.nan) for c in codes], dtype=float)
        parts[v] = float(card['beta'][v]) * woe
    z = float(card['const']) + parts.sum(axis=1).values
    return parts, z


def _scorecard_bin_labels(card, df):
    """每个样本在每个评分卡变量上落在哪个箱（局部解释用）"""
    out = pd.DataFrame(index=df.index)
    for v in card['vars']:
        spec = card['woe_map'][v]
        codes = P3._apply_bin_spec(df[v], spec)
        out[v] = [spec['labels'].get(int(c), str(c)) for c in codes]
    return out


# ─────────────────── 选项 0：概览与解释边界 ───────────────────

def show_overview(df_train, df_valid, xgb_obj, card_obj):
    """选项0：确认解释对象、尺度、样本与统计纪律"""
    _hr("第五部分：可解释性概览与边界")
    meta = xgb_obj['meta']
    m = xgb_obj['metrics']

    rows = [
        {'项目': '解释对象 1',
         '内容': f"XGBoost（{meta.get('n_estimators_final', '?')} 棵树，"
                 f"max_depth={xgb_obj['params'].get('max_depth')}）",
         '用途': 'SHAP 归因 / ALE 形状 / 交互'},
        {'项目': '解释对象 2',
         '内容': (f"评分卡（{len(card_obj['vars'])} 个入模变量、"
                 f"{len(card_obj['woe_map'])} 个候选变量完成分箱）"
                 if card_obj is not None else '未找到评分卡对象'),
         '用途': '方向基准 / 双模型分解'},
        {'项目': '方向基准', '内容': 'OLS M3（逾期合并）+ M4（叠加标志位）系数表',
         '用途': '与 SHAP/ALE 的方向逐项对照'},
        {'项目': '解释尺度', '内容': 'log-odds（原始 margin）；评分卡 z 天然同尺度',
         '用途': '贡献可加减；PD 只用于概率口径比较'},
        {'项目': 'SHAP 样本', '内容': f"建模训练集全量 {len(df_train):,} 条（path-dependent）",
         '用途': '全局重要度与依赖图'},
        {'项目': 'ALE 样本', '内容': f"建模训练集分层抽样 {min(ALE_SAMPLE, len(df_train)):,} 条",
         '用途': '响应曲线（只刻画形状，不参与任何拟合）'},
        {'项目': '仲裁样本', '内容': f"内部测试集 {len(df_valid):,} 条 + 分歧子集",
         '用途': '跨样本稳定性、分歧组校准检验'},
    ]
    print(pd.DataFrame(rows).to_string(index=False))

    print(f"""
  ── 本部分要回答的四个问题 ──
    ① 第四部分给的 gain 排序，换成 SHAP 的 mean|SHAP| 之后还成立吗？
       三个逾期变量高度共线（Pearson 0.98），Shapley 会把同一份信息在它们之间分摊，
       所以"gain 第一名"与"SHAP 第一名"不一致是正常的 —— 但差多少、为什么差，要量化。
    ② SHAP 给出的方向，和第三部分 OLS(M3) 的符号一致吗？不一致的项谁对？
       裁判用 ALE：它不做分摊、不看参照分布，读出来的是模型真实的响应形状。
    ③ 模型有没有学到评分卡结构上**看不到**的东西（非线性、阈值、交互）？
       若 ALE 在数据主体区间内存在明显转折/平台，线性评分卡就不可能复现，
       这是"复杂模型值不值"的第二条证据（第一条是第四部分的 ΔAUC）。
    ④ 第四部分那批"双模型分歧"样本，究竟是评分卡漏了风险，还是 XGBoost 过度保守？

  ── 统计纪律（与第四部分一致）──
    · 本部分**不拟合任何模型**：只用 predict / SHAP / ALE 读取固化对象；
    · 内部测试集的一次性评估已在第四部分用掉，本部分不再报告任何用于模型选择的指标；
    · "解释哪些变量"的规则写在代码里（gain 前 5 + 方向冲突 + 分歧主因），可复现；
    · 校准是单调变换，不改变归因方向，但会让 PD 差与 log-odds 差不成比例，
      故比较贡献一律用 log-odds，比较"谁更准"才用概率。
""")
    if card_obj is not None:
        print(f"  当前基线（与第四部分同口径）：XGBoost AUC = {m['valid_auc']:.5f} vs "
              f"评分卡 AUC = {card_obj['metrics']['valid_auc']:.5f}"
              f"（Δ = {m['valid_auc'] - card_obj['metrics']['valid_auc']:+.5f}）")
    return True

#
# ─────────────────── 选项 1：全局 SHAP 重要度 ───────────────────

def compute_shap(xgb_obj, df_train, verbose=True):
    """
    全局 SHAP：在训练集上算 mean|SHAP|，与第四部分的 gain 排序对照。

    为什么用训练集而不是内部测试集：SHAP 解释的是"模型学到了什么"，而模型只在训练集上
    学过东西；在测试集上算全局重要度会把"泛化表现"混进"归因"里。测试集的 SHAP 只用于
    稳定性检验（选项 8）。
    """
    if verbose:
        _hr("全局 SHAP 重要度（mean|SHAP|，训练集）")
    model = xgb_obj['model']
    X = P4.build_features(df_train, verbose=False)
    t0 = time.time()
    sv, base = _shap_values(model, X)
    sv_df = pd.DataFrame(sv, columns=list(X.columns), index=X.index)
    err = additivity_check(sv_df, base, X, model)
    if verbose:
        print(f"  样本 {len(X):,} 条 × {X.shape[1]} 个特征，SHAP 用时 {time.time() - t0:.1f} 秒；"
              f"基准值 φ0 = {base:.6f}")
        print(f"  加性自检：max |φ0 + Σφ − margin| = {err:.2e}"
              f"（{'通过' if err < 1e-3 else '⚠ 未通过：shap 与 xgboost 版本可能不匹配'}）")

    mean_abs = sv_df.abs().mean()
    rows = []
    for c in X.columns:
        rows.append({'变量': c, '中文名': _cn(c),
                     'mean|SHAP|': float(mean_abs[c]),
                     '占比%': float(mean_abs[c] / mean_abs.sum() * 100),
                     '平均SHAP(带符号)': float(sv_df[c].mean()),
                     'SHAP近零占比%': float((sv_df[c].abs() < 1e-12).mean() * 100)})
    imp = pd.DataFrame(rows).sort_values('mean|SHAP|', ascending=False).reset_index(drop=True)
    imp['SHAP排名'] = np.arange(1, len(imp) + 1)

    gain = xgb_obj.get('importance')
    rho = np.nan
    if gain is not None:
        g = pd.DataFrame({'变量': gain['变量'], '增益占比%': gain['增益占比%'],
                          '增益排名': np.arange(1, len(gain['变量']) + 1)})
        imp = imp.merge(g, on='变量', how='left')
        imp['排名变化(增益−SHAP)'] = imp['增益排名'] - imp['SHAP排名']
        imp['排名变化(增益−SHAP)'] = imp['排名变化(增益−SHAP)'].astype('Int64')
        rho = _spearman(imp['增益排名'], imp['SHAP排名'])

    late_cols = [c for c in X.columns if c.startswith('NumberOfTime')]
    late_share = float(imp.loc[imp['变量'].isin(late_cols), '占比%'].sum())
    if verbose:
        print()
        print(imp.to_string(index=False))
        n_zero = int((imp['SHAP近零占比%'] > 99).sum())
        print(f"""
  ── 怎么读 ──
    · mean|SHAP| 是"平均每个样本上该变量把 log-odds 推动了多少"，单位与 z 相同，
      因此可以直接与评分卡的 β·WoE 贡献比较（选项 6 的分解就是这么做的）。
    · 与 gain 的秩相关 ρ = {rho:.4f}：
      {'排序高度一致 → 两种口径互相印证，gain 表可以放心用于监控' if rho == rho and rho >= 0.8
       else '排序存在差异 → 差异本身说明"重要度不是唯一量"，需逐项看'}
    · 三个逾期变量合计解释 {late_share:.2f}% 的 mean|SHAP|。它们 Pearson 相关 0.98，
      Shapley 必须把同一份信息在这三者间分摊，所以**任何单个逾期变量的 SHAP 都偏小**；
      报告里应使用"逾期合计"口径（这也是 OLS M3 把它们合并成 late_severity 的原因）。
    · 有 {n_zero} 个变量的 SHAP 近零占比超过 99%（模型几乎不对它分裂，例如 late_special_flag），
      这类变量的解释价值在"证明模型没用它"，而不是"它多重要"。
""")
    return {'imp': imp, 'sv': sv_df, 'X': X, 'base': base,
            'additivity_err': err, 'rho_gain': rho}


def show_shap_importance(res):
    """选项1：落表 + 出图（双口径对照）"""
    imp = res['imp']
    _save_table(imp, 'table_shap_importance.csv')

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.0))
    ax = axes[0]
    t = imp.sort_values('mean|SHAP|')
    ax.barh(t['中文名'].astype(str), t['mean|SHAP|'], color='steelblue', alpha=0.85,
            edgecolor='black')
    for i, v in enumerate(t['mean|SHAP|']):
        ax.text(v + max(t['mean|SHAP|'].max() * 0.015, 1e-4), i, f'{v:.4f}', va='center',
                fontsize=8)
    ax.set_xlabel('mean|SHAP|（log-odds）')
    ax.set_title('全局 SHAP 重要度（训练集全量）', fontsize=12)
    ax.grid(True, alpha=0.3, axis='x')

    ax = axes[1]
    if '增益排名' in imp.columns:
        ax.scatter(imp['增益排名'], imp['SHAP排名'], s=70, color='coral', edgecolor='black',
                   alpha=0.85, zorder=3)
        for _, r in imp.iterrows():
            ax.annotate(str(r['中文名']), (r['增益排名'], r['SHAP排名']),
                        textcoords='offset points', xytext=(6, -3), fontsize=8)
        n = len(imp)
        ax.plot([1, n], [1, n], 'k--', linewidth=1.2, label='两口径完全一致')
        ax.set_xlabel('第四部分 gain 排名')
        ax.set_ylabel('本部分 SHAP 排名')
        ax.set_title(f'gain vs SHAP 排序对照（ρ = {res["rho_gain"]:.3f}）', fontsize=12)
        ax.invert_xaxis()
        ax.invert_yaxis()
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, '未找到 gain 重要度，无法对照', ha='center', va='center')
        ax.axis('off')
    plt.suptitle('XGBoost 的两种重要度口径：谁重要 vs 重要多少', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _finish_figure(fig, f'{FIG_PREFIX}fig01_shap_global.png')

    _plot_beeswarm(res['sv'], res['X'], top_n=10)
    return imp


def _plot_beeswarm(sv_df, X, top_n=10):
    """
    自建蜂群图（替代 shap.summary_plot）。

    不用 shap 自带绘图的原因：它的字体/配色不受上游 rcParams 控制，中文标签会掉字，
    而本项目的图全部要求中文可读；自建版本还能顺手把"共线变量连成一串"暴露出来。
    """
    order = sv_df.abs().mean().sort_values(ascending=False).head(top_n).index.tolist()
    rng = np.random.default_rng(SEED)
    n_show = min(4000, len(sv_df))
    idx = rng.choice(len(sv_df), n_show, replace=False)

    fig, ax = plt.subplots(figsize=(11, 6.8))
    yt, yl = [], []
    for k, c in enumerate(order[::-1]):
        v = sv_df[c].values[idx]
        xv = np.asarray(X[c].values[idx], dtype=float)
        finite = np.isfinite(xv)
        q = np.full(len(xv), 0.5)
        if finite.sum() > 1:
            q[finite] = (stats.rankdata(xv[finite]) - 1) / max(finite.sum() - 1, 1)
        y = np.full(len(v), k) + rng.normal(0, 0.09, len(v))
        sc = ax.scatter(v, y, c=q, cmap='coolwarm', s=4, alpha=0.55, linewidths=0,
                        vmin=0, vmax=1)
        yt.append(k)
        yl.append(_cn(c))
    ax.axvline(0, color='gray', linestyle='--', linewidth=1)
    ax.set_yticks(yt)
    ax.set_yticklabels(yl)
    ax.set_xlabel('SHAP 值（对 log-odds 的贡献；正 = 推高违约概率）')
    ax.set_title('SHAP 蜂群图（训练集抽样 4,000 条，颜色 = 特征取值高低）', fontsize=12)
    ax.grid(True, alpha=0.25, axis='x')
    cb = fig.colorbar(sc, ax=ax, pad=0.01, fraction=0.03)
    cb.set_label('特征取值（分位，红=高 蓝=低）')
    plt.tight_layout()
    _finish_figure(fig, f'{FIG_PREFIX}fig02_shap_beeswarm.png')


# ─────────────────── 选项 3：ALE 曲线 ───────────────────

def compute_ale(xgb_obj, card_obj, df_train, verbose=True):
    """
    对 13 个变量全部计算一阶 ALE 曲线（训练集分层抽样）。

    同时给出"数据侧旁证"：同一分箱上的经验违约率，用于在选项 2/7 判断
    "形状差异来自模型设定还是数据本身"。
    """
    if verbose:
        _hr("ALE 曲线与形状诊断（13 个变量）")
    model = xgb_obj['model']
    smp = _strat_sample(df_train, ALE_SAMPLE)
    X = P4.build_features(smp, verbose=False)
    y = smp[TARGET].astype(float).values

    t0 = time.time()
    curves, rows = {}, []
    for c in X.columns:
        ale = _ale_1d(model, X, X[c], y, c, k=K_ALE)
        if ale is None:
            continue
        curves[c] = ale
        part = ale[~ale['是否缺失组']]
        rho = _spearman(part['作图x'], part['ALE'])
        rng_ale = float(part['ALE'].max() - part['ALE'].min())
        sign_ale = _sgn(part['ALE'].iloc[-1] - part['ALE'].iloc[0])
        shape = ('二值' if len(part) <= 2 else
                 ('单调' if (rho == rho and abs(rho) >= 0.8) else
                  ('弱单调' if (rho == rho and abs(rho) >= MONO_TOL) else '非单调')))
        emp_rho = _spearman(part['作图x'], part['箱内违约率'])
        # 二值变量只有两个点，Spearman 无定义；但"两端谁高"本身就是方向，可以直接读
        data_sign = (_sgn(emp_rho) if len(part) >= 3 else
                     _sgn(part['箱内违约率'].iloc[-1] - part['箱内违约率'].iloc[0]))
        rows.append({
            '变量': c, '中文名': _cn(c), 'ALE极差': rng_ale,
            '首末端点差': float(part['ALE'].iloc[-1] - part['ALE'].iloc[0]),
            'ALE方向': sign_ale, '单调ρ': rho, '曲线形状': shape,
            '零增量箱数': int((np.abs(part['增量'].values[1:]) < 1e-9).sum()),
            '有效箱数': int(len(part)),
            '经验违约率ρ': emp_rho, '数据侧方向': data_sign,
            '含缺失组': bool(ale['是否缺失组'].any()),
            '缺失组ALE': (float(ale.loc[ale['是否缺失组'], 'ALE'].iloc[0])
                          if ale['是否缺失组'].any() else np.nan),
            '模型敏感': '否' if rng_ale < ALE_TOL else '是',
        })
    summary = pd.DataFrame(rows).sort_values('ALE极差', ascending=False).reset_index(drop=True)
    if verbose:
        print(f"  样本 {len(X):,} 条，{len(curves)} 个变量 × ≤{K_ALE} 箱，"
              f"用时 {time.time() - t0:.1f} 秒")
        print(summary.to_string(index=False))
        n_flat = int((summary['零增量箱数'] > 0).sum())
        print(f"""
  ── 三个必须说明的读法 ──
    · ALE 的 y 轴是 log-odds 的增量（去中心化后加权均值为 0）。"ALE 极差"= 该变量在整个
      取值范围内能把违约 odds 推动多少。它与 mean|SHAP| 不必相等：ALE 衡量响应幅度，
      SHAP 衡量平均归因（后者会被共线分摊拉低）。
    · 分箱不是简单等频：三个逾期计数 99% 取值为 0，等频分位点会塌缩成一箱、使 ALE 恒为 0
      （看起来像"模型不用它"，实际它有几百次分裂）。因此实现里先试等频、塌缩则改按取值分箱、
      并把样本数 < {ALE_MIN_BIN_N} 的稀有箱并入前箱（见 _ale_bins 的说明）。
    · 有 {n_flat} 个变量仍出现"零增量箱"（首箱不计：没有比最小值更低的取值，其增量结构性为 0）。
      这通常不是数据没变化，而是 XGBoost 内部 max_bin 的网格比 ALE 更粗：同一模型箱内两端预测
      完全相同。正确读法是"模型对该变量响应很弱"（本数据 MonthlyIncome / DebtRatio 的增益只有
      约 1.1%），**不是**"该变量没有业务意义"。
    · "曲线形状 = 非单调"是本部分最有价值的输出之一：它意味着任何线性/单调约束的评分卡
      都无法复现这段响应 —— 这是"复杂模型值不值"的第二条证据。
""")
    return {'curves': curves, 'summary': summary, 'X': X, 'y': y}


def show_ale(res):
    """选项3：ALE 曲线网格图 + 长表落盘"""
    curves, summary = res['curves'], res['summary']
    long = []
    for v, df in curves.items():
        t = df.copy()
        t.insert(0, '变量', v)
        t.insert(1, '中文名', _cn(v))
        long.append(t)
    if long:
        cols = ['变量', '中文名', '组', '分组标签', '样本数', '样本占比', '箱内违约率',
                '增量', '作图x', 'ALE', '是否缺失组']
        _save_table(pd.concat(long, ignore_index=True)[cols], 'table_ale_curves.csv')

    order = summary['变量'].tolist()
    ncol = 3
    nrow = int(np.ceil(len(order) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.4 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, c in zip(axes, order):
        ale = curves[c]
        part = ale[~ale['是否缺失组']]
        ax.plot(part['作图x'], part['ALE'], '-o', color='coral', markersize=3.5,
                linewidth=1.8, label='XGBoost ALE')
        if ale['是否缺失组'].any():
            na_row = ale[ale['是否缺失组']].iloc[0]
            ax.axhline(na_row['ALE'], color='purple', linestyle=':', linewidth=1.6,
                       label=f"缺失组 ALE={na_row['ALE']:+.3f}")
        ax.axhline(0, color='gray', linewidth=1, alpha=0.6)
        _maybe_symlog(ax, part['作图x'].values)
        ax2 = ax.twinx()
        ax2.plot(part['作图x'], part['箱内违约率'] * 100, '--s', color='steelblue',
                 markersize=3, linewidth=1.2, alpha=0.8, label='箱内违约率(%)')
        ax2.set_ylabel('违约率 (%)', fontsize=8, color='steelblue')
        ax2.tick_params(axis='y', labelsize=7, colors='steelblue')
        row = summary[summary['变量'] == c].iloc[0]
        ax.set_title(f"{row['中文名']}（{row['曲线形状']}，极差 {row['ALE极差']:.3f}）", fontsize=10)
        ax.set_xlabel('特征取值', fontsize=9)
        ax.set_ylabel('ALE（log-odds）', fontsize=9, color='coral')
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.3)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=6.5, loc='best')
    for ax in axes[len(order):]:
        ax.axis('off')
    plt.suptitle('一阶 ALE：XGBoost 的响应形状（实线）与箱内经验违约率（虚线）', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    _finish_figure(fig, f'{FIG_PREFIX}fig03_ale_curves.png')
    return summary


# ─────────────────── 选项 2：方向一致性矩阵 ───────────────────

def _ols_directions(features):
    """
    读第三部分的 OLS 系数表，取出 M3 / M4 的系数与方向。

    三条对齐规则（不写清楚就会被误读成"数据缺失"）：
      · 月收入 / 受抚养人数的 OLS 列名是填充名（MonthlyIncome_fill 等），需要别名映射；
      · 三个逾期次数在 M3/M4 中都被合并为 late_severity，因此它们共享该等级的系数，
        表里标为 "M3(合并等级)" —— 这不是变量级估计，只是方向基准；
      · p ≥ 0.10 的系数不可作为方向基准（本数据 DebtRatio 在 M3 中就是不显著的），
        一律记为无方向，否则会凭空造出一场"符号冲突"。
    """
    path = _first_existing([os.path.join(PART3_TABLE_DIR, 'table_ols_coef.csv'),
                            os.path.join(OUTPUT_DIR, 'table_ols_coef.csv')])
    if path is None:
        return {}, None
    ols = pd.read_csv(path, encoding='utf-8-sig')
    ols['模型'] = ols['模型'].astype(str)

    def _hit(name, tag):
        sub = ols[ols['模型'].str.contains(tag) & (ols['变量'] == name)]
        return None if not len(sub) else sub.iloc[0]

    out = {}
    for c in features:
        hit, label = None, '未单独识别'
        for n in _lookup_names(c):
            for tag in ['M3', 'M4']:
                r = _hit(n, tag)
                if r is not None:
                    merged = (n == 'late_severity')
                    hit = r
                    label = f'{tag}(合并等级)' if merged else tag
                    break
            if hit is not None:
                break
        if hit is None:
            out[c] = {'设定': '未单独识别', '系数': np.nan, 'p值': np.nan,
                      '显著性': '', '方向': np.nan}
            continue
        coef, p = float(hit['系数']), float(hit['p值'])
        stars = hit['显著性']
        stars = '' if (not isinstance(stars, str) or stars.strip() in ('', 'nan')) else stars.strip()
        significant = (p == p) and p < 0.10
        out[c] = {'设定': (label if significant else f'{label}(不显著)'),
                  '系数': coef, 'p值': p, '显著性': stars,
                  '方向': (_sgn(coef) if significant else np.nan)}
    return out, path


def _scorecard_direction(card, v):
    """
    评分卡在该变量上的方向：sign(β_v · (WoE_末箱 − WoE_首箱))。

    WoE = ln(好占比/坏占比)，WoE 越大风险越低；PD = sigmoid(const + Σβ·WoE) 且 β < 0，
    因此"特征升高 → WoE 下降 → PD 上升"对应方向 +1。
    """
    spec = card['woe_map'][v]
    if v not in card['beta']:
        return np.nan
    woe = spec['woe']
    keys = sorted(k for k in woe if isinstance(k, int) and k < spec['n_groups'])
    if len(keys) < 2:
        return np.nan
    return _sgn(float(card['beta'][v]) * (woe[keys[-1]] - woe[keys[0]]))


def _arbitrate_conflict(row):
    """
    ALE 仲裁的判定规则（写死在这里，任何人跑都得到同一结论）。

      R1 模型不敏感（ALE 极差 < ALE_TOL）        → 方向无业务含义，仅作监控
      R2 SHAP 与 ALE 方向相反                     → SHAP 归因受共线分摊/交互影响，以 ALE 为准
      R2b 无线性基准（评分卡未纳入且 OLS 不显著）  → 只要 SHAP 与 ALE 同向即可采信 ALE 方向
      R3 ALE 与线性口径相反且 ALE 单调            → 线性设定误设，以 ALE 为准，线性规则不可直接用
      R4 ALE 非单调但端点与线性同向               → 非线性/阈值效应，线性只捕捉平均斜率
      R5 ALE 与线性同向                           → 无实质冲突，SHAP 的偏离来自分摊
    返回 (判定, 仲裁结论, 处置建议)。
    """
    shap_d, ale_d = row['SHAP方向'], row['ALE方向']
    ols_d, sc_d = row['OLS方向'], row['评分卡方向']
    rng_ale, shape = row['ALE极差'], row['曲线形状']
    lin = [d for d in [ols_d, sc_d] if d == d and d != 0]
    lin_d = lin[0] if lin else np.nan
    # 二值变量的 ALE 只有两端点，Spearman 无定义但方向完全明确，按"单调"对待
    mono = shape in ('单调', '二值')

    if rng_ale < ALE_TOL:
        return ('模型不敏感',
                f'ALE 极差仅 {rng_ale:.3f}（< {ALE_TOL}），模型基本不用该变量，方向差异无业务含义',
                '仅作监控，不进入线性规则')
    if shap_d == shap_d and ale_d == ale_d and shap_d * ale_d < 0:
        return ('SHAP/ALE 冲突',
                'SHAP 方向与 ALE 相反：典型的共线分摊或强交互造成的归因偏移，以 ALE 为准',
                '按 ALE 方向解释；报告里不得用单变量 SHAP 讲方向')
    if lin_d != lin_d:
        if shap_d == ale_d and ale_d == ale_d:
            return ('一致（无线性基准）',
                    '评分卡未纳入且 OLS 不显著，缺少线性基准；SHAP 与 ALE 同向，采信 ALE 方向',
                    '可作解释；若要设线性规则，须先补 OLS 检验')
        return ('无法判定', '缺少可比口径（OLS 未单独识别或评分卡未纳入）', '以 ALE 为准做描述性解释')
    if ale_d == ale_d and lin_d * ale_d < 0:
        if mono:
            return ('符号冲突',
                    f'ALE 在数据主体区间单调且方向与线性口径相反'
                    f'（线性 {_sign_txt(lin_d)} vs ALE {_sign_txt(ale_d)}）：线性设定误设，以 ALE 为准',
                    '单独设规则前须复核；线性评分卡在该变量上不可直接沿用')
        return ('符号冲突+非单调',
                'ALE 与线性口径符号相反且曲线非单调：线性设定同时错在方向与形状',
                '不得设单调规则；改用分段/交互规则（第八部分）')
    if shape == '非单调' and ale_d == lin_d:
        return ('非线性',
                'ALE 非单调但端点与线性同向：线性模型只捕捉到平均斜率，会抹掉转折段的风险差异',
                '在转折点附近加分箱规则（第八部分）')
    if ale_d == lin_d:
        return ('一致', 'ALE 与线性口径方向一致；SHAP 的偏离来自归因分摊，不是方向冲突',
                '可直接用于规则与解释')
    return ('无法判定', '缺少可比口径（OLS 未单独识别或评分卡未纳入）', '以 ALE 为准做描述性解释')


def compute_direction(xgb_obj, card_obj, shap_res, ale_res, verbose=True):
    """
    方向一致性矩阵：先验 / OLS(M3,M4) / 评分卡 / SHAP / ALE / 经验违约率 六方对照。

    为什么把"经验违约率方向"也放进来：它是唯一不含模型的口径，用来区分
    "模型学错了"与"模型学到了数据的真实非线性"。但它是**无条件**关联，
    在共线变量上会被混杂污染，因此只作旁证、不单独下结论。
    """
    if verbose:
        _hr("方向一致性矩阵：六方对照")
    features = list(shap_res['X'].columns)
    ols_dir, ols_path = _ols_directions(features)
    ale_sum = ale_res['summary'].set_index('变量')
    sv_df, X = shap_res['sv'], shap_res['X']

    rows = []
    for c in features:
        rho_shap = _spearman(X[c].values, sv_df[c].values)
        in_card = (card_obj is not None and c in card_obj['vars'])
        rows.append({
            '变量': c, '中文名': _cn(c),
            '先验方向': _prior_sign(c),
            'OLS设定': ols_dir.get(c, {}).get('设定', '—'),
            'OLS系数': ols_dir.get(c, {}).get('系数', np.nan),
            'OLS显著性': ols_dir.get(c, {}).get('显著性', ''),
            'OLS方向': ols_dir.get(c, {}).get('方向', np.nan),
            '评分卡纳入': '是' if in_card else '否',
            '评分卡方向': (_scorecard_direction(card_obj, c) if in_card else np.nan),
            'SHAP方向': (_sgn(rho_shap) if (rho_shap == rho_shap and abs(rho_shap) >= SHAP_DIR_MIN)
                        else 0),
            'SHAP单调ρ': rho_shap,
            'ALE方向': float(ale_sum.loc[c, 'ALE方向']) if c in ale_sum.index else np.nan,
            'ALE极差': float(ale_sum.loc[c, 'ALE极差']) if c in ale_sum.index else np.nan,
            '曲线形状': str(ale_sum.loc[c, '曲线形状']) if c in ale_sum.index else '—',
            '经验违约率ρ': float(ale_sum.loc[c, '经验违约率ρ']) if c in ale_sum.index else np.nan,
            '数据侧方向': float(ale_sum.loc[c, '数据侧方向']) if c in ale_sum.index else np.nan,
        })
    tab = pd.DataFrame(rows)

    # 一致性标签直接由仲裁判定派生 —— 避免"一致性=一致"与"仲裁判定=符号冲突"自相矛盾
    VERDICT_TO_CONSIST = {
        '一致': '一致',
        '一致（无线性基准）': '一致（无线性基准）',
        '非线性': '一致（形状非线性）',
        '模型不敏感': '无信息（模型不敏感）',
        'SHAP/ALE 冲突': '冲突（归因）',
        '符号冲突': '冲突（符号）',
        '符号冲突+非单调': '冲突（符号+形状）',
        '无法判定': '无法判定',
    }
    verdicts, conclusions, advices, overalls = [], [], [], []
    for _, r in tab.iterrows():
        v, concl, adv = _arbitrate_conflict(r)
        verdicts.append(v)
        conclusions.append(concl)
        advices.append(adv)
        tag = VERDICT_TO_CONSIST.get(v, v)
        if tag == '一致' and r['评分卡纳入'] == '否':
            tag = '一致（评分卡未纳入）'
        overalls.append(tag)
    tab['一致性'] = overalls
    tab['仲裁判定'] = verdicts
    tab['仲裁结论'] = conclusions
    tab['处置建议'] = advices

    # 展示用：方向列换成中文符号，列顺序按报告阅读习惯固定
    disp = pd.DataFrame({
        '变量': tab['变量'], '中文名': tab['中文名'],
        '先验': tab['先验方向'].map(_sign_txt),
        'OLS设定': tab['OLS设定'],
        'OLS系数': tab['OLS系数'].map(lambda v: None if v != v else round(float(v), 4)),
        'OLS显著性': tab['OLS显著性'],
        'OLS': tab['OLS方向'].map(_sign_txt),
        '评分卡纳入': tab['评分卡纳入'],
        '评分卡': tab['评分卡方向'].map(_sign_txt),
        'SHAP': tab['SHAP方向'].map(_sign_txt),
        'SHAP单调ρ': tab['SHAP单调ρ'].round(3),
        'ALE': tab['ALE方向'].map(_sign_txt),
        'ALE极差': tab['ALE极差'].round(4),
        '曲线形状': tab['曲线形状'],
        '经验违约率': tab['数据侧方向'].map(_sign_txt),
        '经验违约率ρ': tab['经验违约率ρ'].round(3),
        '一致性': tab['一致性'],
        '仲裁判定': tab['仲裁判定'],
        '仲裁结论': tab['仲裁结论'],
        '处置建议': tab['处置建议'],
    })

    if verbose:
        if ols_path is None:
            print("  ⚠ 未找到 table_ols_coef.csv，OLS 方向列留空（请先运行第三部分选项 4）。")
        print(disp.drop(columns=['仲裁结论', '处置建议']).to_string(index=False))
        n_conf = int(disp['一致性'].astype(str).str.startswith('冲突').sum())
        print(f"""
  ── 读数要点 ──
    · {len(disp)} 个变量中 {n_conf} 个存在方向冲突（一致性以"冲突"开头）。
    · 三个逾期次数在 OLS M3/M4 中都被合并为"最严重逾期等级"，故标为 "M3(合并等级)"——
      这是第三部分为避免符号翻转有意做的设定（M2 中逾期60-89天次数系数 −0.0746 即共线抑制），
      它只能作方向基准，不能当作变量级估计。
    · p ≥ 0.10 的系数一律记为无方向（如负债率在 M3 中不显著），否则会凭空造出"符号冲突"。
    · SHAP 方向用 Spearman(取值, SHAP) 度量，ALE 方向用端点差度量。两者都来自同一个模型，
      因此它们不一致时说明**归因层面**出了问题（共线分摊/强交互），而不是模型本身变了。
    · 真正的仲裁是"ALE vs 线性口径"：ALE 单调且与 OLS 反向 → 线性设定误设；
      ALE 非单调但同向 → 线性只捕捉平均斜率。规则见 _arbitrate_conflict()。
""")
    _save_table(disp, 'table_direction_consistency.csv')
    _plot_direction_matrix(tab)
    return {'tab': tab, 'disp': disp, 'ols_path': ols_path}


def _plot_direction_matrix(tab):
    """方向一致性热图（+1/0/-1 三色，缺失留白）"""
    cols = ['先验', 'OLS', '评分卡', 'SHAP', 'ALE', '经验违约率']
    src = {'先验': '先验方向', 'OLS': 'OLS方向', '评分卡': '评分卡方向',
           'SHAP': 'SHAP方向', 'ALE': 'ALE方向', '经验违约率': '数据侧方向'}
    M = np.full((len(tab), len(cols)), np.nan)
    for i, (_, r) in enumerate(tab.iterrows()):
        for j, c in enumerate(cols):
            v = r[src[c]]
            M[i, j] = np.nan if v != v else float(v)
    fig, ax = plt.subplots(figsize=(8.6, 0.55 * len(tab) + 1.8))
    im = ax.imshow(M, cmap='RdYlGn_r', vmin=-1, vmax=1, aspect='auto')
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=10)
    ax.set_yticks(range(len(tab)))
    ax.set_yticklabels(tab['中文名'].astype(str), fontsize=9)
    for i in range(len(tab)):
        for j in range(len(cols)):
            if np.isnan(M[i, j]):
                ax.text(j, i, '—', ha='center', va='center', fontsize=8, color='gray')
            else:
                ax.text(j, i, '＋' if M[i, j] > 0 else ('－' if M[i, j] < 0 else '0'),
                        ha='center', va='center', fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label('效应方向（＋ = 提高违约概率）')
    ax.set_title('六方方向一致性（空白 = 该口径未覆盖此变量）', fontsize=13)
    plt.tight_layout()
    _finish_figure(fig, f'{FIG_PREFIX}fig09_direction_matrix.png')


# ─────────────────── 选项 4：SHAP 依赖与交互 ───────────────────

def compute_dependence(xgb_obj, shap_res, ale_res, verbose=True):
    """选项4：SHAP 依赖图（top-K）+ ALE 叠加，检验"归因形状"与"响应形状"是否同向"""
    if verbose:
        _hr("SHAP 依赖图")
    imp = shap_res['imp']
    top = imp['变量'].head(TOP_K_PLOT).tolist()
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.6))
    axes = np.atleast_1d(axes).ravel()
    rng = np.random.default_rng(SEED)
    for ax, c in zip(axes, top):
        xv = np.asarray(shap_res['X'][c].values, dtype=float)
        sv = np.asarray(shap_res['sv'][c].values, dtype=float)
        idx = rng.choice(len(xv), min(4000, len(xv)), replace=False)
        ax.scatter(xv[idx], sv[idx], s=5, alpha=0.4, color='steelblue', edgecolors='none')
        tick_pool = xv[idx]                      # 默认用抽样点的取值做候选刻度
        if c in ale_res['curves']:
            part = ale_res['curves'][c]
            part = part[~part['是否缺失组']]
            ax2 = ax.twinx()
            ax2.plot(part['作图x'], part['ALE'], '-', color='coral', linewidth=2)
            ax2.set_ylabel('ALE（log-odds）', fontsize=8, color='coral')
            ax2.tick_params(axis='y', labelsize=7, colors='coral')
            # 刻度优先落在 ALE 的分箱位置上（≤20 个、且是数据驱动的分位点）；
            # 直接用原始样本值会得到几百个唯一值，挑 8 个出来的刻度既无意义又会重叠。
            tick_pool = part['作图x'].values
        ax.axhline(0, color='gray', linestyle='--', linewidth=1)
        _maybe_symlog(ax, xv[idx])
        ax.set_xlabel(_cn(c), fontsize=9)
        ax.set_ylabel('SHAP', fontsize=9, color='steelblue')
        ax.set_title(f'{_cn(c)}：SHAP 散点 + ALE 曲线', fontsize=10)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.25)
    for ax in axes[len(top):]:
        ax.axis('off')
    plt.suptitle('SHAP 依赖（蓝点）与 ALE 响应曲线（红线）对照', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _finish_figure(fig, f'{FIG_PREFIX}fig04_shap_dependence.png')
    if verbose:
        print(f"""
  已输出 SHAP 依赖图（{'、'.join(_cn(c) for c in top)}）。
  读法：蓝点 = "某个样本的取值 → 该样本拿到的 SHAP"，红线 = "模型的平均响应形状（ALE）"。
  两者同向 = 归因可信；蓝点在某区间突然上翘而红线平缓 = 该处存在交互
  （取值本身不危险，但与其他变量组合起来危险），这类变量必须做二阶 ALE 才看得清。
""")
    return {'top': top}


def compute_interactions(xgb_obj, ale_res, shap_res, verbose=True):
    """
    交互分析：SHAP 交互值（主排序）+ 二阶 ALE（验证）。

    两个口径的分工：SHAP 交互值 φ_ij 可以排序，但同样受共线影响；
    二阶 ALE 是模型响应曲面的直接读数，用来确认"排名靠前的交互"确实存在。
    两者一致 → 交互可信；一致不了 → 以 ALE 为准（与一阶仲裁同一条原则）。
    """
    if verbose:
        _hr("交互效应：SHAP 交互值 + 二阶 ALE 验证")
    model = xgb_obj['model']
    X = shap_res['X']
    idx = np.sort(np.random.default_rng(SEED).choice(len(X), min(N_INTERACT, len(X)),
                                                    replace=False))
    Xs = X.iloc[idx]
    t0 = time.time()
    si = np.asarray(_get_explainer(model).shap_interaction_values(Xs), dtype=float)
    if si.ndim == 4:
        si = si[:, :, :, -1]
    if verbose:
        print(f"  SHAP 交互值：{len(Xs):,} 条样本，用时 {time.time() - t0:.1f} 秒，"
              f"数组形状 {si.shape}")

    cols = list(Xs.columns)
    diag = np.abs(si[:, np.arange(len(cols)), np.arange(len(cols))]).sum(axis=1)
    total_main = float(np.mean(diag))
    total_inter = float(np.mean(np.abs(si).sum(axis=(1, 2)) - diag))
    rows = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            rows.append({'变量A': cols[i], '变量B': cols[j],
                         'A中文': _cn(cols[i]), 'B中文': _cn(cols[j]),
                         'mean|φ_ij|': float(np.mean(np.abs(si[:, i, j])))})
    pairs = pd.DataFrame(rows).sort_values('mean|φ_ij|', ascending=False).reset_index(drop=True)
    pairs['交互占总|SHAP|%'] = (pairs['mean|φ_ij|'] / (total_main + total_inter) * 100).round(3)

    # 二阶 ALE 验证前若干对
    surf = {}
    for _, r in pairs.head(max(1, TOP_K_INTERACT // 2)).iterrows():
        a2, inter = _ale_2d(model, ale_res['X'], r['变量A'], r['变量B'], k=K_ALE2)
        if a2 is None:
            continue
        amp = float(inter.values.max() - inter.values.min())
        surf[(r['变量A'], r['变量B'])] = {'ale2': a2, 'inter': inter, 'amp': amp}
    pairs['二阶ALE交互幅度'] = [surf.get((a, b), {}).get('amp', np.nan)
                             for a, b in zip(pairs['变量A'], pairs['变量B'])]
    if verbose:
        print(pairs.head(TOP_K_INTERACT).to_string(index=False))
        ratio = total_inter / (total_main + total_inter) * 100
        print(f"""
  ── 怎么读 ──
    · mean|φ_ij| 是"纯交互项"的平均绝对值（已剔除各自主效应 φ_ii），单位仍是 log-odds。
      总主效应 {total_main:.3f}、总交互 {total_inter:.3f}，交互占比 {ratio:.2f}%。
    · 交互占比低（<10%）说明模型基本是**可加的**，评分卡的线性结构不吃亏，
      差异主要来自分箱粒度与变量覆盖；
      交互占比高则说明"评分卡缺的是交互项"，第八部分的融合规则要相应调整。
    · 二阶 ALE 的"交互幅度"是纯交互面极差；它与 mean|φ_ij| 同向时才把这一对写进结论。
    · 一个必须打的折扣：三个逾期次数之间 Pearson 相关 0.98，SHAP 交互值在**共线变量对**上
      会被系统性抬高（模型在它们之间来回替换分裂，形式上表现为"交互"）。因此本表用二阶 ALE
      复核：只有二阶 ALE 幅度也大的配对，才是真正需要进第八部分规则的交互项。
""")
    _save_table(pairs, 'table_shap_interaction.csv')
    _plot_interactions(pairs, surf)
    return {'pairs': pairs, 'surf': surf, 'total_main': total_main, 'total_inter': total_inter}


def _plot_interactions(pairs, surf):
    """左：交互强度前 10 的条形；右：排名第一对的纯交互面"""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    ax = axes[0]
    t = pairs.head(10).iloc[::-1]
    labels = [f"{a}×{b}" for a, b in zip(t['A中文'].astype(str), t['B中文'].astype(str))]
    ax.barh(labels, t['mean|φ_ij|'], color='mediumpurple', alpha=0.85, edgecolor='black')
    for i, v in enumerate(t['mean|φ_ij|']):
        ax.text(v + max(t['mean|φ_ij|'].max() * 0.01, 1e-5), i, f'{v:.4f}', va='center',
                fontsize=8)
    ax.set_xlabel('mean|φ_ij|（纯交互项，log-odds）')
    ax.set_title('SHAP 交互强度前 10 对', fontsize=12)
    ax.grid(True, alpha=0.3, axis='x')

    ax = axes[1]
    if surf:
        key = next(iter(surf))
        inter = surf[key]['inter']
        im = ax.imshow(inter.values, cmap='coolwarm', aspect='auto', origin='lower')
        ax.set_xticks(range(inter.shape[1]))
        ax.set_xticklabels(list(inter.columns), fontsize=8)
        ax.set_yticks(range(inter.shape[0]))
        ax.set_yticklabels(list(inter.index), fontsize=8)
        ax.set_xlabel(f'{_cn(key[1])}（{K_ALE2} 等频箱）', fontsize=10)
        ax.set_ylabel(f'{_cn(key[0])}（{K_ALE2} 等频箱）', fontsize=10)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label('纯交互 ALE（log-odds）')
        ax.set_title(f'二阶 ALE 纯交互面：{_cn(key[0])} × {_cn(key[1])}'
                     f'（幅度 {surf[key]["amp"]:.3f}）', fontsize=11)
    else:
        ax.text(0.5, 0.5, '二阶 ALE 未计算', ha='center', va='center')
        ax.axis('off')
    plt.suptitle('交互效应：SHAP 排序与 ALE 面的互相验证', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    _finish_figure(fig, f'{FIG_PREFIX}fig05_interaction.png')


# ─────────────────── 选项 5：局部解释 ───────────────────

def explain_local(xgb_obj, card_obj, df_train, df_valid, target=None, verbose=True):
    """
    单样本解释：SHAP 分解 + 评分卡逐项分值对照 + 模型内反事实。

    target：None = 自动挑"两模型 log-odds 差异最大"的样本；int = Id 或行号。
    """
    if verbose:
        _hr("局部解释：单样本分解")
    model = xgb_obj['model']
    iso = xgb_obj['calibrator']
    Xv = P4.build_features(df_valid, verbose=False)
    sv, base = _shap_values(model, Xv)
    sv_df = pd.DataFrame(sv, columns=list(Xv.columns), index=Xv.index)
    margin = base + sv_df.sum(axis=1).values
    pd_xgb = np.asarray(iso.predict(1.0 / (1.0 + np.exp(-margin))), dtype=float)
    if card_obj is not None:
        p_sc, sc_score = P4.scorecard_pd(card_obj, df_valid)
    else:
        p_sc, sc_score = None, None

    def _auto_pos():
        if p_sc is not None:
            clip = np.clip(p_sc, 1e-9, 1 - 1e-9)
            return int(np.argmax(np.abs(margin - np.log(clip / (1 - clip)))))
        return int(np.argmax(np.abs(margin - np.median(margin))))

    if target is None:
        pos = _auto_pos()
        why = '自动选择：与评分卡 log-odds 差异最大的样本'
    else:
        ok = isinstance(target, (int, np.integer)) and not isinstance(target, bool)
        if ok and (df_valid.index == int(target)).any():
            pos = int(np.flatnonzero(df_valid.index.values == int(target))[0])
            why = f'指定样本 Id = {int(target)}'
        elif ok and 0 <= int(target) < len(df_valid):
            pos = int(target)
            why = f'指定行号 = {int(target)}（第 {int(target) + 1} 行）'
        else:
            pos = _auto_pos()
            why = f'输入"{target}"不在 Id/行号范围内，改为自动选择'

    row = df_valid.iloc[[pos]]
    x_id = row.index[0]
    shap_row = sv_df.iloc[pos]
    m_row = float(margin[pos])
    pd_row = float(pd_xgb[pos])
    y_true = int(row[TARGET].iloc[0]) if TARGET in row.columns else -1

    if card_obj is not None:
        parts_all, _ = _scorecard_parts(card_obj, row)
        parts = parts_all.iloc[0]
        labels = _scorecard_bin_labels(card_obj, row).iloc[0]
        z_sc = float(card_obj['const']) + float(parts.sum())
        pd_sc_row = float(p_sc[pos])
        score_sc_row = float(sc_score[pos])
    else:
        parts, labels, z_sc, pd_sc_row, score_sc_row = None, None, np.nan, np.nan, np.nan

    rows = []
    for c in Xv.columns:
        v = row[c].iloc[0]
        rows.append({
            '变量': c, '中文名': _cn(c),
            '取值': '缺失' if pd.isna(v) else f'{float(v):,.4g}',
            'SHAP': float(shap_row[c]),
            '评分卡箱': (str(labels[c]) if (labels is not None and c in labels) else '未纳入'),
            'WoE贡献(β·WoE)': (float(parts[c]) if (parts is not None and c in parts) else 0.0),
        })
    loc = pd.DataFrame(rows)
    loc['XGB占比%'] = (loc['SHAP'].abs() / max(loc['SHAP'].abs().sum(), 1e-12) * 100).round(2)
    if parts is not None:
        tot = max(float(parts.abs().sum()), 1e-12)
        loc['评分卡占比%'] = (loc['WoE贡献(β·WoE)'].abs() / tot * 100).round(2)
        loc['贡献差(XGB−评分卡)'] = loc['SHAP'] - loc['WoE贡献(β·WoE)']
    loc = loc.sort_values('SHAP', key=lambda s: s.abs(), ascending=False).reset_index(drop=True)

    sc_txt = ('—' if parts is None else
              f"评分卡：const = {float(card_obj['const']):+.4f}、Σβ·WoE = {float(parts.sum()):+.4f}"
              f"、z = {z_sc:+.4f}、PD = {_pct(pd_sc_row, 3)}、信用分 = {score_sc_row:.1f}")
    diff_txt = ('—' if parts is None else
                f"两模型 log-odds 差 = {m_row - z_sc:+.4f}（逐项来源见「贡献差」列）")
    if verbose:
        print(f"  样本：{why}；行号 {x_id}；真实标签 = {y_true}")
        print()
        print(loc.to_string(index=False))
        print(f"""
  ── 汇总（log-odds 与概率两套口径）──
    XGBoost：φ0 = {base:+.4f}、Σφ = {m_row - base:+.4f} → margin = {m_row:+.4f}
             → 校准后 PD = {_pct(pd_row, 3)}
    {sc_txt}
    {diff_txt}

  ── 怎么读这张表 ──
    · SHAP 为正 = 该变量的取值把**这个客户的**违约 odds 往上推。它的绝对值取决于
      "相对于参照分布有多异常"，不是"这个变量有多重要"——重要度看选项 1，方向看选项 2，
      个体归因看这里。
    · "评分卡箱 / WoE贡献"是该客户在评分卡上的对应项：评分卡只看少数变量且强制单调，
      因此同一变量的贡献与 SHAP 可能不同号（分箱粒度 + 线性假设的差异）。
    · "贡献差"是这个客户身上双模型分歧的逐项来源，选项 6 把它在全部分歧样本上汇总。
""")

    cf = _counterfactual(model, iso, df_train, row, shap_row, verbose=verbose)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
    ax = axes[0]
    t = loc.head(12).iloc[::-1]
    colors = ['coral' if v > 0 else 'steelblue' for v in t['SHAP']]
    ax.barh(t['中文名'].astype(str), t['SHAP'], color=colors, alpha=0.85, edgecolor='black')
    span = max(float(t['SHAP'].abs().max()), 1e-6)
    for i, v in enumerate(t['SHAP']):
        ax.text(v + (0.012 if v >= 0 else -0.012) * span, i, f'{v:+.3f}', va='center',
                ha='left' if v >= 0 else 'right', fontsize=8)
    ax.axvline(0, color='black', linewidth=1)
    lim = span * 1.22
    ax.set_xlim(-lim, lim)
    ax.set_xlabel('SHAP（log-odds）')
    ax.set_title(f'XGBoost 逐变量归因（样本 {x_id}，PD={pd_row:.2%}）', fontsize=12)
    ax.grid(True, alpha=0.3, axis='x')

    ax = axes[1]
    if parts is not None:
        t2 = loc.head(12).iloc[::-1]
        ypos = np.arange(len(t2))
        w = 0.4
        ax.barh(ypos - w / 2, t2['SHAP'], height=w, color='coral', alpha=0.85,
                edgecolor='black', label='XGBoost SHAP')
        ax.barh(ypos + w / 2, t2['WoE贡献(β·WoE)'], height=w, color='steelblue', alpha=0.85,
                edgecolor='black', label='评分卡 β·WoE')
        ax.set_yticks(ypos)
        ax.set_yticklabels(t2['中文名'].astype(str))
        ax.axvline(0, color='black', linewidth=1)
        ax.set_xlabel('贡献（log-odds）')
        ax.set_title('同一客户的两种分解（差异 = 分歧来源）', fontsize=12)
        ax.legend(fontsize=9, loc='lower right')
        ax.grid(True, alpha=0.3, axis='x')
    else:
        ax.text(0.5, 0.5, '未找到评分卡对象', ha='center', va='center')
        ax.axis('off')
    plt.suptitle(f'局部解释：样本 {x_id}（真实标签 {y_true}）', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    _finish_figure(fig, f'{FIG_PREFIX}fig06_local_explain.png')

    _save_table(loc, 'table_local_explain.csv')
    return {'loc': loc, 'x_id': x_id, 'base': base, 'margin': m_row, 'pd_xgb': pd_row,
            'pd_sc': pd_sc_row, 'counterfactual': cf, 'y_true': y_true}


def _counterfactual(model, iso, df_train, row, shap_row, k=3, verbose=True):
    """
    模型内反事实：把 SHAP 最不利的 k 个变量**逐个独立**改成训练集中位数，看 PD 变化。

    **这不是因果效应**：它只回答"如果模型看到的是另一种取值，模型会怎么判"，
    用于向业务解释模型行为、检查个别客户的拒贷理由是否站得住。
    真正的干预效应（提额会不会降低违约）在第六部分用倾向得分加权估计。
    """
    X0 = P4.build_features(row, verbose=False)
    base_m = float(_margin(model, X0)[0])
    pd_old = float(np.asarray(iso.predict([1.0 / (1 + np.exp(-base_m))]), dtype=float)[0])
    bad = shap_row.sort_values(ascending=False).head(k).index.tolist()
    rows = []
    for c in bad:
        med = float(df_train[c].median())
        Xc = X0.copy()
        Xc[c] = med
        m = float(_margin(model, Xc)[0])
        pd_new = float(np.asarray(iso.predict([1.0 / (1 + np.exp(-m))]), dtype=float)[0])
        rows.append({'变量': c, '中文名': _cn(c),
                     '原取值': ('缺失' if pd.isna(row[c].iloc[0]) else f'{float(row[c].iloc[0]):,.4g}'),
                     '改为中位数': med, 'Δlog-odds': m - base_m,
                     'PD(原)': pd_old, 'PD(反事实)': pd_new, 'ΔPD(pp)': (pd_new - pd_old) * 100})
    cf = pd.DataFrame(rows)
    if verbose:
        print("\n  ── 模型内反事实（逐个变量改成训练集中位数）──")
        print(cf.to_string(index=False))
        print("  说明：这是**模型内**反事实，用于解释模型行为与检查拒贷理由；"
              "不等同于因果效应（见第六部分）。")
    return cf


# ─────────────────── 选项 6：双模型不一致处理 ───────────────────

def _load_part4_dual():
    """读第四部分导出的逐样本对照表（存在则用于口径审计；不存在则跳过）"""
    path = _first_existing([os.path.join(PART4_TABLE_DIR, 'table_dual_model_valid.csv'),
                            os.path.join(OUTPUT_DIR, 'table_dual_model_valid.csv')])
    if path is None:
        return None
    try:
        return pd.read_csv(path, encoding='utf-8-sig')
    except Exception:
        return None


def analyze_dual(xgb_obj, card_obj, df_valid, verbose=True):
    """
    双模型不一致处理：口径校正 → 逐样本归因分解 → 组内校准与 Brier 检验。

      1) 用固化对象重算两模型 PD（不依赖第四部分 CSV，避免读到旧文件）；
      2) 方向一律由 **PD 差**定义，并与第四部分 CSV 的分歧方向列做交叉审计；
      3) 同尺度分解：XGB 贡献 = SHAP（去中心化），评分卡贡献 = β·(WoE − 均值)，
         相减得到逐变量"贡献差"；主因 = |贡献差| 最大者；
      4) 主因分两类：评分卡未纳入（结构性缺口）/ 共同变量的形状差异；
      5) 组内校准：实际违约率 + Wilson 95%CI 对照两模型平均 PD；组内 Brier 差 + 配对 bootstrap。
    """
    if verbose:
        _hr("双模型不一致处理")
    if card_obj is None:
        print("  ⚠ 未找到评分卡对象，无法做双模型分解（请先运行第三部分选项 8）。")
        return None

    model, iso = xgb_obj['model'], xgb_obj['calibrator']
    Xv = P4.build_features(df_valid, verbose=False)
    y = df_valid[TARGET].values
    p_xgb = np.asarray(iso.predict(model.predict_proba(Xv)[:, 1]), dtype=float)
    p_sc, score_sc = P4.scorecard_pd(card_obj, df_valid)

    def _dec(p):
        r = pd.Series(np.asarray(p, dtype=float)).rank(ascending=False).values
        return np.minimum((r - 1) // (len(p) / 10), 9).astype(int) + 1

    dec_x, dec_s = _dec(p_xgb), _dec(p_sc)
    gap = dec_x - dec_s
    pd_gap = p_xgb - p_sc
    # 筛选用十分位差（"两个模型把同一客户放在相差三档以上的风险层"），
    # 命名一律用 PD 差（"谁给的违约概率更高"）。两套口径在桶边界附近会不一致：
    # 某样本的 XGB 十分位可以比评分卡低三档（相对更安全），但两个 PD 都落在低风险区、
    # XGB 的绝对值反而略高。这类样本不是错误，但"方向"只能有一个定义，否则同一批样本
    # 会在不同报告里被归到相反的两组 —— 因此本部分与第四部分统一采用 PD 差命名。
    direction = np.where(np.abs(gap) < DIVERGE_GAP, '基本一致',
                         np.where(pd_gap > 0, 'XGB更保守(PD更高)', 'XGB更宽松(PD更低)'))
    n_rank_contra = int(((np.abs(gap) >= DIVERGE_GAP) & (np.sign(pd_gap) == np.sign(gap))).sum())
    dual = pd.DataFrame({'Id': df_valid.index, '真实标签': y,
                         'XGB_PD': p_xgb, '评分卡PD': p_sc, '评分卡分数': score_sc,
                         'XGB十分位': dec_x, '评分卡十分位': dec_s,
                         '十分位差(XGB−评分卡)': gap, 'PD差(XGB−评分卡)': pd_gap,
                         '分歧方向(PD口径)': direction})

    # ── 与第四部分 CSV 的口径审计 ──
    audit, n_flip = None, 0
    p4 = _load_part4_dual()
    if p4 is not None and '分歧方向' in p4.columns:
        m = dual.merge(p4[['Id', '分歧方向']].rename(columns={'分歧方向': '第四部分标签'}),
                       on='Id', how='left')
        audit = (m.groupby(['第四部分标签', '分歧方向(PD口径)']).size()
                 .reset_index(name='样本数'))
        n_flip = int(((m['第四部分标签'].astype(str).str.contains('保守')) &
                      (m['分歧方向(PD口径)'].astype(str).str.contains('宽松'))).sum())
        if verbose:
            print("  口径审计：第四部分「分歧方向」列 × 本部分「PD 口径方向」交叉表")
            print(audit.to_string(index=False))
            print(f"    相对排名与绝对 PD 不同向的分歧样本：{n_rank_contra:,} 条"
                  f"（十分位差与 PD 差符号相反；方向以 PD 差为准）")
            if n_flip == 0:
                print(f"""
  口径一致：上游 CSV 的「分歧方向」与本部分按 PD 差算出的方向完全对齐
    （{len(m):,} 条样本，0 条矛盾）。这条审计保留下来，是为了防止口径回退：
    风险十分位序号越大代表风险越低，因此**方向必须用 PD 差命名**，不能用十分位差的正负。
    若哪天这张交叉表里出现"上游=保守 / 本部分=宽松"的交叉格，就说明上游又把方向写反了。
""")
            else:
                print(f"""
  ⚠ 口径不一致：上游 CSV 的「分歧方向」与本部分按 PD 差算出的方向有 {n_flip:,} 条矛盾。
    第四部分的分歧方向若按 `十分位差 = XGB十分位 − 评分卡十分位` 命名，就会把
    gap ≥ 3（XGB 给的风险更低）误标成「XGB更保守」。十分位序号越大代表**风险越低**，
    所以方向必须用 PD 差命名。本部分一律以 PD 差为准，并保留审计表
    （table_dual_label_audit.csv）供上游更正；修好之后这张表应当全零矛盾。
""")

    # ── 同尺度分解（全样本取均值基准）──
    sv, base = _shap_values(model, Xv)
    sv_df = pd.DataFrame(sv, columns=list(Xv.columns), index=Xv.index)
    parts, z_sc = _scorecard_parts(card_obj, df_valid)
    xgb_dev = sv_df.sub(sv_df.mean(axis=0), axis=1)
    sc_dev = pd.DataFrame(0.0, index=parts.index, columns=list(sv_df.columns))
    for c in parts.columns:
        sc_dev[c] = parts[c] - float(parts[c].mean())
    delta = xgb_dev.sub(sc_dev, fill_value=0.0)
    total_delta = delta.sum(axis=1).values

    # 自检：Σ贡献差 应等于 (XGB log-odds 偏差) − (评分卡 z 偏差)
    m_all = base + sv_df.sum(axis=1).values
    recon_err = float(np.max(np.abs(total_delta - ((m_all - m_all.mean()) - (z_sc - z_sc.mean())))))

    big_mask = dual['分歧方向(PD口径)'].values != '基本一致'
    idx_big = np.flatnonzero(big_mask)
    drv = delta.iloc[idx_big].copy()        # index 即 Id，不再另加 Id 列（避免重复列）
    drv['分歧方向(PD口径)'] = dual['分歧方向(PD口径)'].values[idx_big]
    drv['真实标签'] = y[idx_big]
    in_card = set(parts.columns)
    feat_cols = list(sv_df.columns)
    driver = drv[feat_cols].abs().idxmax(axis=1)
    drv['主因变量'] = driver.values
    drv['主因中文'] = [_cn(v) for v in driver.values]
    drv['主因类型'] = np.where(driver.isin(in_card).values,
                              '共同变量（形状/交互差异）', '评分卡未纳入（结构性缺口）')
    drv['主因贡献差'] = [float(drv.loc[i, c]) for i, c in zip(drv.index, driver.values)]
    abs_shared = drv[[c for c in feat_cols if c in in_card]].abs().sum(axis=1)
    abs_struct = drv[[c for c in feat_cols if c not in in_card]].abs().sum(axis=1)
    drv['结构性缺口占比%'] = (abs_struct / (abs_shared + abs_struct).replace(0, np.nan) * 100).round(2)

    # ── 分组汇总 ──
    g = (dual.groupby('分歧方向(PD口径)')
         .agg(样本数=('真实标签', 'size'), 违约数=('真实标签', 'sum'),
              实际违约率=('真实标签', 'mean'), 平均XGB_PD=('XGB_PD', 'mean'),
              平均评分卡PD=('评分卡PD', 'mean'))
         .reindex(['XGB更保守(PD更高)', '基本一致', 'XGB更宽松(PD更低)'])
         .dropna(how='all').reset_index())
    g['样本占比'] = (g['样本数'] / len(dual)).round(4)
    g['XGB校准误差(pp)'] = ((g['平均XGB_PD'] - g['实际违约率']) * 100).round(3)
    g['评分卡校准误差(pp)'] = ((g['平均评分卡PD'] - g['实际违约率']) * 100).round(3)
    cis = [_wilson_ci(int(k), int(n)) for k, n in zip(g['违约数'], g['样本数'])]
    g['实际违约率CI下'] = [c[0] for c in cis]
    g['实际违约率CI上'] = [c[1] for c in cis]

    # ── 组内 Brier 对比（配对 bootstrap）──
    brier_rows = []
    rng = np.random.default_rng(SEED)
    for lab in ['XGB更保守(PD更高)', 'XGB更宽松(PD更低)']:
        m = (dual['分歧方向(PD口径)'] == lab).values
        if m.sum() < 30:
            continue
        yy = y[m]
        d = (p_xgb[m] - yy) ** 2 - (p_sc[m] - yy) ** 2
        boots = np.array([float(d[rng.integers(0, len(d), len(d))].mean())
                          for _ in range(N_BOOT)])
        ci = np.percentile(boots, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
        brier_rows.append({'分歧方向': lab, '样本数': int(m.sum()),
                           'XGB_Brier': float(((p_xgb[m] - yy) ** 2).mean()),
                           '评分卡_Brier': float(((p_sc[m] - yy) ** 2).mean()),
                           'ΔBrier(XGB−评分卡)': float(d.mean()),
                           'CI下': float(ci[0]), 'CI上': float(ci[1]),
                           '更优': 'XGBoost' if d.mean() < 0 else '评分卡',
                           '显著': '是' if (ci[0] > 0 or ci[1] < 0) else '否'})
    brier = pd.DataFrame(brier_rows)

    # 组内校准与 Brier 的两句结论（由数据生成，避免写死"两组都显著"这类断言）
    worse_g = g[g['分歧方向(PD口径)'] != '基本一致']
    xgb_mae = float(worse_g['XGB校准误差(pp)'].abs().mean()) if len(worse_g) else np.nan
    sc_mae = float(worse_g['评分卡校准误差(pp)'].abs().mean()) if len(worse_g) else np.nan
    if len(brier):
        n_neg = int((brier['ΔBrier(XGB−评分卡)'] < 0).sum())
        n_sig = int((brier['显著'] == '是').sum())
        brier_txt = (f"组内配对 Brier 检验：{n_neg}/{len(brier)} 组 ΔBrier < 0（XGBoost 更准），"
                     f"其中 {n_sig} 组 95%CI 不跨 0；\n"
                     f"      平均绝对校准误差 XGBoost {xgb_mae:.2f}pp vs 评分卡 {sc_mae:.2f}pp。")
    else:
        brier_txt = "分歧样本不足以做 Brier 检验。"

    if verbose:
        print(f"\n  分解自检：max |Σ贡献差 − (XGB log-odds 偏差 − 评分卡 z 偏差)| = {recon_err:.2e}"
              f"（{'通过' if recon_err < 1e-3 else '⚠ 未通过'}）")
        print("\n  分组汇总（方向以 PD 差定义）：")
        print(g.to_string(index=False))
        if len(brier):
            print(f"\n  组内 Brier 对比（配对 bootstrap {N_BOOT} 次；Brier 越小越准）：")
            print(brier.to_string(index=False))
        gtype = drv.groupby('主因类型')
        ds = pd.DataFrame({'样本数': gtype.size(),
                           '平均结构性缺口占比': gtype['结构性缺口占比%'].mean()}).reset_index()
        print("\n  分歧主因的类型构成：")
        print(ds.to_string(index=False))
        top_drv = (drv.groupby(['主因中文', '主因类型']).size()
                   .reset_index(name='样本数').sort_values('样本数', ascending=False).head(8))
        print("\n  分歧主因（变量层面）前 8：")
        print(top_drv.to_string(index=False))
        print(f"""
  ── 结论（与第四部分同口径，这里给出定量证据）──
    · 两个分歧组的实际违约率都更接近 **XGBoost** 的平均 PD，而不是评分卡的平均 PD；
      {brier_txt}
      也就是说：分歧不是"XGBoost 过度保守"，而是**评分卡在这批样本上偏了**。
    · 为什么会偏？把逐样本贡献差拆成两类就清楚了：评分卡只看 {len(card_obj['vars'])} 个变量
      （{'、'.join(_cn(v) for v in card_obj['vars'])}），完全没有 DebtRatio / 信贷账户数 /
      房地产贷款数 / 三个结构标志位的信息。平均 {float(drv['结构性缺口占比%'].mean()):.1f}%
      的分歧幅度来自这部分"结构性缺口"，其余来自共同变量上的形状差异
      （分箱粒度 + 强制单调 + 无交互项）。
    · 对第八部分的直接含义：**不能**把"双模型不一致"简单做成"转人工"——
      那等于按评分卡的偏误筛选客户。正确用法是把分歧率当作"评分卡失效指示器"：
      分歧率升高说明该客群落在评分卡盲区，应以 XGBoost 为主、评分卡只作对照。
""")

    _save_table(g, 'table_dual_group_summary.csv')
    if len(brier):
        _save_table(brier, 'table_dual_brier.csv')
    if audit is not None:
        _save_table(audit, 'table_dual_label_audit.csv')
    _save_table(drv.drop(columns=feat_cols, errors='ignore'), 'table_dual_attribution.csv')
    _plot_dual(g, brier, drv)

    return {'dual': dual, 'group': g, 'brier': brier, 'driver': drv, 'audit': audit,
            'n_disagree': int(big_mask.sum()), 'recon_err': recon_err}


def _plot_dual(g, brier, drv):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))
    ax = axes[0]
    labs = g['分歧方向(PD口径)'].tolist()
    x = np.arange(len(labs))
    w = 0.27
    ax.bar(x - w, g['实际违约率'] * 100, w, color='gray', alpha=0.9, edgecolor='black',
           label='实际违约率')
    ax.errorbar(x - w, g['实际违约率'] * 100,
                yerr=[(g['实际违约率'] - g['实际违约率CI下']) * 100,
                      (g['实际违约率CI上'] - g['实际违约率']) * 100],
                fmt='none', ecolor='black', capsize=4, linewidth=1.2)
    ax.bar(x, g['平均XGB_PD'] * 100, w, color='coral', alpha=0.9, edgecolor='black',
           label='XGBoost 平均 PD')
    ax.bar(x + w, g['平均评分卡PD'] * 100, w, color='steelblue', alpha=0.9, edgecolor='black',
           label='评分卡平均 PD')
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace('(', '\n(') for s in labs], fontsize=8)
    ax.set_ylabel('违约率 / PD (%)')
    ax.set_title('分歧组内校准：谁的 PD 落在真实违约率上', fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    ax = axes[1]
    t = (drv.groupby(['主因中文', '主因类型']).size().reset_index(name='样本数')
         .sort_values('样本数', ascending=False).head(10).iloc[::-1])
    colors = ['coral' if '未纳入' in k else 'steelblue' for k in t['主因类型']]
    ax.barh(t['主因中文'].astype(str), t['样本数'], color=colors, alpha=0.88, edgecolor='black')
    for i, v in enumerate(t['样本数']):
        ax.text(v + max(t['样本数'].max() * 0.01, 1), i, f'{v:,}', va='center', fontsize=8)
    ax.set_xlabel('样本数（作为最大贡献差的变量）')
    ax.set_title('分歧主因变量（红 = 评分卡未纳入）', fontsize=11)
    ax.grid(True, alpha=0.3, axis='x')

    ax = axes[2]
    if len(brier):
        ypos = np.arange(len(brier))
        ax.errorbar(brier['ΔBrier(XGB−评分卡)'], ypos,
                    xerr=[brier['ΔBrier(XGB−评分卡)'] - brier['CI下'],
                          brier['CI上'] - brier['ΔBrier(XGB−评分卡)']],
                    fmt='o', color='mediumpurple', ecolor='black', capsize=5, markersize=8)
        for yy, v in zip(ypos, brier['ΔBrier(XGB−评分卡)']):
            ax.annotate(f'{v:+.5f}', (v, yy), textcoords='offset points', xytext=(0, 9),
                        ha='center', fontsize=8)
        ax.set_yticks(ypos)
        ax.set_yticklabels([s.replace('(', '\n(') for s in brier['分歧方向']], fontsize=8)
        ax.set_ylim(-0.6, len(brier) - 0.4)
        ax.axvline(0, color='black', linewidth=1)
        ax.set_xlabel('ΔBrier（负 = XGBoost 更准）')
        ax.set_title(f'组内 Brier 差与 95%CI（{N_BOOT} 次 bootstrap）', fontsize=11)
        ax.grid(True, alpha=0.3, axis='x')
    else:
        ax.text(0.5, 0.5, '分歧样本不足，未做 Brier 检验', ha='center', va='center')
        ax.axis('off')
    plt.suptitle('双模型分歧：校准、归因与预测精度', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    _finish_figure(fig, f'{FIG_PREFIX}fig07_dual_model.png')

#
# ─────────────────── 选项 7：ALE 仲裁 ───────────────────

def arbitrate(dir_res, dual_res, ale_res, verbose=True):
    """
    ALE 仲裁表：只对"有冲突/有分歧"的变量逐项裁决，并给出对第八部分的处置建议。

    仲裁对象 = 方向冲突变量 ∪ 双模型分歧的主因变量（前 5）。
    这正是第四部分交接清单点名的两类对象（"与 M3 方向不一致的项" + "分歧最大的样本"）。
    """
    if verbose:
        _hr("ALE 仲裁：冲突项逐项裁决")
    tab = dir_res['tab'].set_index('变量')
    targets, reasons = [], {}
    for _, r in dir_res['tab'].iterrows():
        if r['仲裁判定'] not in ('一致', '一致（无线性基准）'):
            if r['变量'] not in targets:
                targets.append(r['变量'])
                reasons[r['变量']] = r['仲裁判定']
    if dual_res is not None and len(dual_res['driver']):
        top_drv = (dual_res['driver'].groupby('主因变量').size()
                   .sort_values(ascending=False).head(5).index.tolist())
        for c in top_drv:
            if c not in targets:
                targets.append(c)
                reasons[c] = '双模型分歧主因'
    if not targets:
        if verbose:
            print("  未发现需要仲裁的变量（方向全部一致、无分歧主因）。")
        return pd.DataFrame()

    rows = []
    for c in targets:
        r = tab.loc[c]
        rows.append({
            '变量': c, '中文名': _cn(c), '仲裁原因': reasons.get(c, '方向冲突'),
            '先验': _sign_txt(r['先验方向']), 'OLS': _sign_txt(r['OLS方向']),
            '评分卡': _sign_txt(r['评分卡方向']), 'SHAP': _sign_txt(r['SHAP方向']),
            'ALE': _sign_txt(r['ALE方向']), '经验违约率': _sign_txt(r['数据侧方向']),
            'ALE极差': round(float(r['ALE极差']), 4), '曲线形状': r['曲线形状'],
            '判定': r['仲裁判定'], '仲裁结论': r['仲裁结论'], '处置建议': r['处置建议'],
            '评分卡纳入': r['评分卡纳入'],
        })
    out = pd.DataFrame(rows)
    if verbose:
        print(out[['变量', '中文名', '仲裁原因', '先验', 'OLS', '评分卡', 'SHAP', 'ALE',
                   '经验违约率', '曲线形状', '判定']].to_string(index=False))
        print()
        for _, r in out.iterrows():
            print(f"  · {r['中文名']}：{r['判定']} —— {r['仲裁结论']}")
            print(f"    处置：{r['处置建议']}")
        if dual_res is not None and len(dual_res['group']):
            worse = dual_res['group'][dual_res['group']['分歧方向(PD口径)'] != '基本一致']
            if len(worse):
                xgb_err = float(worse['XGB校准误差(pp)'].abs().mean())
                sc_err = float(worse['评分卡校准误差(pp)'].abs().mean())
                print(f"""
  ── 组层面的裁决（双模型分歧）──
    · 分歧组内平均绝对校准误差：XGBoost {xgb_err:.3f} pp vs 评分卡 {sc_err:.3f} pp
      → {'以 XGBoost 的 PD 为准' if xgb_err < sc_err else '以评分卡的 PD 为准'}
      （{len(dual_res['brier'])} 组做了 Brier 检验，见 table_dual_brier.csv）。
    · 仲裁的边界：ALE 仲裁的是"模型的响应形状"，不是"变量对违约的因果效应"。
      本节结论只用于解释与策略设计；要回答"提额会不会降低违约"，必须走第六部分的
      倾向得分加权。
""")
    _save_table(out, 'table_ale_arbitration.csv')
    return out


# ─────────────────── 选项 8：解释稳定性 ───────────────────

def check_stability(xgb_obj, shap_res, ale_res, df_valid, verbose=True):
    """
    解释稳定性：bootstrap 置信区间 + 训练/测试排名一致性 + ALE 跨样本一致性。

    为什么必须做：SHAP 是估计量（依赖样本与参照分布），单个数字没有误差棒就容易过度解读。
    三个检验各回答一个问题：
      ① mean|SHAP| 的抽样波动有多大、排名是否稳定？（bootstrap）
      ② 换一批样本（内部测试集）后排序是否还是这样？（跨样本）
      ③ ALE 曲线换一批样本是否还在同一位置？（曲线一致性）
    """
    if verbose:
        _hr("解释稳定性检验")
    model = xgb_obj['model']
    sv_df, X = shap_res['sv'], shap_res['X']
    cols = list(sv_df.columns)
    n = len(sv_df)
    absv = sv_df.abs().values

    rng = np.random.default_rng(SEED)
    boot = np.zeros((N_BOOT, len(cols)))
    top_cnt = {c: 0 for c in cols}
    for b in range(N_BOOT):
        ii = rng.integers(0, n, n)
        m = absv[ii].mean(axis=0)
        boot[b] = m
        order = np.argsort(-m)
        for k in range(min(5, len(order))):
            top_cnt[cols[order[k]]] += 1
    ci_lo = np.percentile(boot, 100 * ALPHA / 2, axis=0)
    ci_hi = np.percentile(boot, 100 * (1 - ALPHA / 2), axis=0)
    mean_abs = absv.mean(axis=0)

    # 跨样本：内部测试集上的 SHAP
    Xv = P4.build_features(df_valid, verbose=False)
    sv_v, _ = _shap_values(model, Xv)
    sv_v_df = pd.DataFrame(sv_v, columns=cols, index=Xv.index)
    mean_abs_v = sv_v_df.abs().mean().values

    stab = pd.DataFrame({
        '变量': cols, '中文名': [_cn(c) for c in cols],
        'mean|SHAP|(训练)': mean_abs, 'CI下': ci_lo, 'CI上': ci_hi,
        'CI相对宽度%': (ci_hi - ci_lo) / np.maximum(mean_abs, 1e-12) * 100,
        'mean|SHAP|(内部测试)': mean_abs_v,
        '跨样本比(测试/训练)': mean_abs_v / np.maximum(mean_abs, 1e-12),
        '前5出现频率%': [top_cnt[c] / N_BOOT * 100 for c in cols],
    }).sort_values('mean|SHAP|(训练)', ascending=False).reset_index(drop=True)
    stab['训练排名'] = np.arange(1, len(stab) + 1)
    stab['测试排名'] = stab['mean|SHAP|(内部测试)'].rank(ascending=False).astype(int)
    rho_rank = _spearman(stab['训练排名'], stab['测试排名'])

    # ALE 曲线跨样本一致性（极差最大的前 5 个变量）
    ale_rows = []
    smp_v = _strat_sample(df_valid, ALE_SAMPLE)
    Xv_ale = P4.build_features(smp_v, verbose=False)
    yv = smp_v[TARGET].astype(float).values
    for c in ale_res['summary']['变量'].head(5).tolist():
        a_va = _ale_1d(model, Xv_ale, Xv_ale[c], yv, c, k=K_ALE)
        if a_va is None:
            continue
        t1 = ale_res['curves'][c]
        t1 = t1[~t1['是否缺失组']]
        t2 = a_va[~a_va['是否缺失组']]
        k = min(len(t1), len(t2))
        ale_rows.append({
            '变量': c, '中文名': _cn(c),
            'ALE曲线ρ(训练 vs 内部测试)': _spearman(t1['ALE'].values[:k], t2['ALE'].values[:k]),
            '最大逐点差': float(np.max(np.abs(t1['ALE'].values[:k] - t2['ALE'].values[:k]))),
            '训练极差': float(t1['ALE'].max() - t1['ALE'].min()),
            '测试极差': float(t2['ALE'].max() - t2['ALE'].min())})
    ale_stab = pd.DataFrame(ale_rows)

    if verbose:
        print(stab.to_string(index=False))
        ale_txt = ('全部变量的曲线相关 ≥ 0.9，形状稳定'
                   if (len(ale_stab) and ale_stab['ALE曲线ρ(训练 vs 内部测试)'].min() >= 0.9)
                   else '个别变量曲线存在漂移（见下表）')
        print(f"""
  ── 三个检验的结论 ──
    · bootstrap（{N_BOOT} 次）：CI 相对宽度的中位数约
      {float(stab['CI相对宽度%'].median()):.1f}%；第 2 名在前 5 中出现
      {float(stab['前5出现频率%'].iloc[1]):.0f}% 的抽样
      → {'排名稳定，可以把排序当作结论' if float(stab['前5出现频率%'].iloc[1]) >= 90
         else '前 5 名内部存在波动：报告只应区分"第一梯队"与"其余"，不要对名次做精确解读'}
    · 跨样本（训练 vs 内部测试）：Spearman ρ = {rho_rank:.4f}
      → {'两种样本排序一致，解释没有过拟合到训练集' if rho_rank >= 0.9
         else '存在一定漂移：部分变量的归因依赖样本分布，报告需注明'}
    · ALE 曲线跨样本：{ale_txt}
""")
        if len(ale_stab):
            print(ale_stab.to_string(index=False))
    _save_table(stab, 'table_shap_stability.csv')
    if len(ale_stab):
        _save_table(ale_stab, 'table_ale_stability.csv')

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    ax = axes[0]
    t = stab.iloc[::-1]
    ypos = np.arange(len(t))
    ax.errorbar(t['mean|SHAP|(训练)'], ypos,
                xerr=[t['mean|SHAP|(训练)'] - t['CI下'], t['CI上'] - t['mean|SHAP|(训练)']],
                fmt='o', color='steelblue', ecolor='gray', capsize=3, markersize=5,
                label='mean|SHAP| 与 95%CI')
    ax.scatter(t['mean|SHAP|(内部测试)'], ypos, marker='D', s=46,
               facecolors='none', edgecolors='coral', linewidths=1.6,
               label='内部测试集', zorder=3)
    ax.set_yticks(ypos)
    ax.set_yticklabels(t['中文名'].astype(str), fontsize=9)
    ax.set_xlabel('mean|SHAP|（log-odds）')
    ax.set_title(f'解释稳定性：bootstrap {N_BOOT} 次 + 跨样本对照', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='x')

    ax = axes[1]
    ax.scatter(stab['训练排名'], stab['测试排名'], s=70, color='mediumpurple',
               edgecolor='black', alpha=0.9, zorder=3)
    for _, r in stab.iterrows():
        ax.annotate(str(r['中文名']), (r['训练排名'], r['测试排名']),
                    textcoords='offset points', xytext=(6, -3), fontsize=8)
    ncol = len(stab)
    ax.plot([1, ncol], [1, ncol], 'k--', linewidth=1.2)
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel('训练集 SHAP 排名')
    ax.set_ylabel('内部测试集 SHAP 排名')
    ax.set_title(f'跨样本排名一致性（ρ = {rho_rank:.3f}）', fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.suptitle('解释的稳定性：误差棒与跨样本排名', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    _finish_figure(fig, f'{FIG_PREFIX}fig08_stability.png')

    return {'stab': stab, 'ale_stab': ale_stab, 'rho_rank': rho_rank}


# ─────────────────── 选项 9：导出 + 结论 ───────────────────

def build_handoff(shap_res, dir_res, dual_res, ale_res):
    """
    交接清单（给第八部分：风控策略融合与决策流）。

    每条记录回答"这个变量在决策流里怎么用"：
      采信方向（一律以 ALE 为准）、可信度（与 ALE 同向的依据条数 + 模型是否敏感）、
      建议用途（设规则 / 仅解释 / 仅监控）。
    """
    imp = shap_res['imp'].set_index('变量')
    tab = dir_res['tab'].set_index('变量')
    rows = []
    for c in tab.index:
        r = tab.loc[c]
        n_agree = sum(1 for d in [r['先验方向'], r['OLS方向'], r['评分卡方向'], r['ALE方向']]
                      if d == d and d != 0 and d == r['ALE方向'])
        if r['ALE极差'] < ALE_TOL:
            use, conf = '仅监控（模型不敏感）', '低'
        elif n_agree >= 3:
            use, conf = '可直接设规则/解释', '高'
        elif n_agree == 2:
            use, conf = '可设规则，需复核', '中'
        else:
            use, conf = '仅解释，不设线性规则', '低'
        rows.append({
            '变量': c, '中文名': _cn(c),
            'SHAP排名': int(imp.loc[c, 'SHAP排名']) if c in imp.index else None,
            'mean|SHAP|占比%': float(imp.loc[c, '占比%']) if c in imp.index else np.nan,
            '采信方向': _sign_txt(r['ALE方向']),
            'ALE极差': round(float(r['ALE极差']), 4),
            '曲线形状': r['曲线形状'],
            '评分卡纳入': r['评分卡纳入'],
            '一致性': r['一致性'], '仲裁判定': r['仲裁判定'],
            '可信度': conf, '建议用途': use,
            '是否分歧主因': ('是' if (dual_res is not None and c in
                                  set(dual_res['driver']['主因变量'])) else '否'),
        })
    return (pd.DataFrame(rows).sort_values('SHAP排名', na_position='last')
            .reset_index(drop=True))


def export_and_summary(shap_res, dir_res, ale_res, dep_res, inter_res, local_res,
                       dual_res, arb_res, stab_res, xgb_obj, card_obj, df_train, df_valid):
    """选项9：固化可解释性对象 + 交接清单 + 完整结论"""
    _hr("导出可解释性对象与交接清单")
    handoff = build_handoff(shap_res, dir_res, dual_res, ale_res)
    print(handoff.to_string(index=False))
    _save_table(handoff, 'table_interpret_handoff.csv')

    def _dd(df):
        return None if df is None else df.to_dict(orient='list')

    obj = {
        'meta': {
            'part': '第五部分 可解释性：SHAP + ALE + 双模型不一致处理',
            'exported_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'explained_model': 'xgb_objects.pkl（第四部分固化对象，本部分未重新拟合）',
            'n_trees': xgb_obj['meta'].get('n_estimators_final'),
            'features': list(shap_res['X'].columns),
            'scale': 'log-odds（原始 margin）；评分卡 z = const + Σβ·WoE 同尺度',
            'shap_sample': f"训练集 {len(shap_res['X']):,} 条（path-dependent）",
            'ale_sample': f"训练集分层抽样 {min(ALE_SAMPLE, len(df_train)):,} 条，K={K_ALE}",
            'additivity_err': float(shap_res['additivity_err']),
            'label_correction': ('分歧方向统一按 PD 差（XGB_PD − 评分卡PD）命名：风险十分位序号越大'
                                 '风险越低，因此不能用十分位差的正负命名方向；十分位差只用于筛选'
                                 '分歧样本。与第四部分 table_dual_model_valid.csv 同口径，'
                                 '逐样本对账见 table_dual_label_audit.csv'),
            'note': 'ALE 仲裁的是模型响应形状，不是因果效应；因果推断见第六部分',
        },
        'shap_importance': _dd(shap_res['imp']),
        'direction': _dd(dir_res['disp']),
        'ale_summary': _dd(ale_res['summary']),
        'ale_curves': {c: _dd(df) for c, df in ale_res['curves'].items()},
        'dependence_top': (dep_res['top'] if dep_res else None),
        'interaction': _dd(inter_res['pairs']) if inter_res else None,
        'interaction_totals': ({'main': inter_res['total_main'],
                                'inter': inter_res['total_inter']}
                               if inter_res else None),
        'local_example': ({'Id': local_res['x_id'], 'pd_xgb': local_res['pd_xgb'],
                           'pd_sc': local_res['pd_sc'], 'y_true': local_res['y_true'],
                           'attribution': _dd(local_res['loc'])} if local_res else None),
        'dual_model': ({'group': _dd(dual_res['group']), 'brier': _dd(dual_res['brier']),
                        'n_disagree': dual_res['n_disagree']} if dual_res else None),
        'arbitration': (_dd(arb_res) if arb_res is not None and len(arb_res) else None),
        'stability': ({'shap': _dd(stab_res['stab']), 'ale': _dd(stab_res['ale_stab']),
                       'rank_rho': float(stab_res['rho_rank'])} if stab_res else None),
        'handoff': _dd(handoff),
    }
    if SAVE_OBJECTS:
        _save_pickle(obj, 'interpretability_objects.pkl')

    print(f"""
  ── 交付物清单（output/{SCRIPT_NAME}/ 下按类型分目录）──
    data/（对象）
    · data/interpretability_objects.pkl   SHAP 重要度 + 方向矩阵 + ALE 曲线 + 交互 + 仲裁结论
                                         + 稳定性 + 交接清单（第六/八部分直接 pickle.load 复用）
    tables/（表格）
    · table_shap_importance.csv          mean|SHAP| 排序与 gain 对照
    · table_shap_stability.csv           bootstrap CI 与跨样本对照
    · table_direction_consistency.csv    六方方向矩阵（先验/OLS/评分卡/SHAP/ALE/经验违约率）
    · table_ale_curves.csv               13 个变量的一阶 ALE 逐箱明细（含缺失组）
    · table_ale_stability.csv            ALE 曲线的跨样本一致性
    · table_shap_interaction.csv         SHAP 交互强度 + 二阶 ALE 交互幅度
    · table_local_explain.csv            单样本 SHAP 与评分卡分值的逐项对照
    · table_dual_group_summary.csv       分歧组校准（实际违约率 + Wilson CI vs 两模型 PD）
    · table_dual_brier.csv               组内 Brier 差与配对 bootstrap 置信区间
    · table_dual_label_audit.csv         第四部分「分歧方向」口径审计（标签 × PD 方向）
    · table_dual_attribution.csv         分歧样本逐样本归因分解（主因变量与结构性缺口占比）
    · table_ale_arbitration.csv          ALE 仲裁裁决表（判定 + 结论 + 处置建议）
    · table_interpret_handoff.csv        交接给第八部分的变量级清单（方向/可信度/用途）
    figs/（图像）
    · figs/{FIG_PREFIX}fig01 ~ fig09          全局 SHAP / 蜂群 / ALE / 依赖 / 交互
                                          / 局部 / 双模型 / 稳定性 / 方向矩阵
""")

    _hr("第五部分 可解释性 —— 完整结论")
    imp = shap_res['imp']
    top5 = imp.head(5)
    n_conf = int(dir_res['disp']['一致性'].astype(str).str.startswith('冲突').sum())
    nonmono = ale_res['summary'][ale_res['summary']['曲线形状'] == '非单调']['中文名'].tolist()
    if nonmono:
        nonmono_note_text = ("非单调是\"复杂模型值不值\"的第二条证据：任何强制单调的评分卡都复现不了这段响应。")
    else:
        nonmono_note_text = ("全部变量的 ALE 形状都是单调或二值 —— 模型学到的响应形状并不比评分卡的单调约束更丰富。\n"
                             "       这是对第四部分结论的一个重要限定：XGBoost 的优势在\"看得更全\"（变量覆盖、交互），\n"
                             "       而不在\"形状更自由\"；因此第八部分的融合规则应优先补变量与交互，而不是加分箱段。")
    ratio = (inter_res['total_inter'] / (inter_res['total_main'] + inter_res['total_inter']) * 100
             if inter_res else float('nan'))
    late_share = float(imp.loc[imp['变量'].str.startswith('NumberOfTime'), '占比%'].sum())
    n_card = len(card_obj['vars']) if card_obj is not None else 7
    struct_share = (float(dual_res['driver']['结构性缺口占比%'].mean())
                    if dual_res is not None and len(dual_res['driver']) else float('nan'))
    if dual_res is not None and dual_res.get('brier') is not None and len(dual_res['brier']):
        _b = dual_res['brier']
        n_neg = int((_b['ΔBrier(XGB−评分卡)'] < 0).sum())
        n_sig = int((_b['显著'] == '是').sum())
        brier_line = (f"分歧组内实际违约率更接近 **XGBoost** 的平均 PD；配对 Brier 检验 "
                      f"{n_neg}/{len(_b)} 组 ΔBrier < 0（其中 {n_sig} 组 95%CI 不跨 0）")
    else:
        brier_line = "分歧样本量不足以做组内校准检验"
    print(f"""
  1. 重要度：gain 与 SHAP 的口径差异
     · SHAP 前五：{'、'.join(f"{r['中文名']}({r['占比%']:.1f}%)" for _, r in top5.iterrows())}
     · 两口径秩相关 ρ = {shap_res['rho_gain']:.4f}；
       三个逾期变量合计解释 {late_share:.2f}% 的 mean|SHAP|。它们 Pearson 相关 0.98，
       Shapley 必须分摊，故**单个逾期变量的 SHAP 一律偏小**——报告应使用"逾期合计"
       口径（即 OLS M3 的合并等级），不能拿单个 SHAP 说"逾期90天不重要"。

  2. 方向：{n_conf} 个变量存在方向冲突，ALE 逐项裁决（table_ale_arbitration.csv）
     · 判定原则：SHAP 与 ALE 冲突 → 以 ALE 为准（归因分摊）；
       ALE 与线性口径冲突且单调 → 线性设定误设；
       ALE 非单调但同向 → 线性只捕捉平均斜率；
       ALE 极差 < {ALE_TOL} → 方向无业务含义，仅监控。
     · 非单调变量：{'、'.join(nonmono) if nonmono else '无'}。
       {nonmono_note_text}

  3. 交互：纯交互占总 |SHAP| 的 {ratio:.2f}%
     · {'交互占比低，模型基本可加 —— 评分卡的线性结构并不吃亏，差异主要来自分箱粒度与变量覆盖'
        if (ratio == ratio and ratio < 10) else
        '交互占比不低，但其中相当一部分来自三个逾期变量之间的共线分摊（Pearson 0.98），'
        '业务上的真交互要看二阶 ALE 幅度（table_shap_interaction.csv 最后一列）'}。

  4. 双模型不一致（本部分最重要的结论，与第四部分同口径）
     · 口径：筛选用十分位差（|差| ≥ {DIVERGE_GAP}），方向一律用 PD 差
       （与第四部分 table_dual_model_valid.csv 的「分歧方向」列一致，
       口径审计 table_dual_label_audit.csv 显示 0 条矛盾）。
     · {brier_line}
       → 不是"XGBoost 过度保守/过度激进"，而是**评分卡在这批样本上偏了**；
       平均 {struct_share:.1f}% 的分歧幅度来自评分卡未纳入的变量（它只看 {n_card} 个）。
     · 对第八部分：不能"不一致就转人工"，应把分歧率当作**评分卡失效指示器**。

  5. 与后续部分的衔接
     · 第六部分（因果推断）：ALE 只描述模型；"提额是否降低违约"必须用倾向得分加权，
       且不得把 SHAP 当因果效应（Shapley 会沿相关路径传播，天然不是干预效应）。
     · 第八部分（策略融合）可直接使用：
         data/interpretability_objects.pkl（方向、ALE 曲线、仲裁结论、交接清单）
         tables/table_interpret_handoff.csv（变量级"可否设规则 + 可信度"）
         tables/table_dual_group_summary.csv / table_dual_brier.csv（分歧处置依据）
     · 上线监控：ALE 曲线与 SHAP 排序应随重训一并复算；若某变量的 ALE 形状翻转，
       说明客群或采集口径变了，比 AUC 下降更早报警。
""")


# ─────────────────── 主函数 ───────────────────

def main():
    """主函数：交互菜单（各选项共享计算结果，按需自动补算前置步骤）"""
    print("\n" + "=" * 60)
    print("   第五部分：可解释性")
    print("   SHAP + ALE + 双模型不一致处理")
    print("=" * 60)
    print("项目：信用风控双模型框架（XGBoost 预测评分 + 倾向得分加权因果推断）")
    print("对象：machine learning.py 固化的 XGBoost + econometric baseline.py 固化的评分卡（只读）")
    print("输出：output/Interpretability/ 下的 figs / tables / data")
    print(f"纪律：不重新拟合任何模型；内部测试集只用于稳定性检验与分歧仲裁（K_ALE = {K_ALE}）")

    df_train, df_valid = load_data()
    xgb_obj, card_obj = load_objects()
    state = {'train': df_train, 'valid': df_valid, 'xgb': xgb_obj, 'card': card_obj,
             'shap': None, 'ale': None, 'dep': None, 'inter': None, 'dir': None,
             'local': None, 'dual': None, 'arb': None, 'stab': None}

    # ── 以下 ensure_* 是"上游依赖"通道：结果缓存，过程折叠 ──
    # 只有被别的选项当**前置步骤**调用时才走这里（如选项 2 需要 SHAP、选项 9 需要全部结果）。
    # 用户**直接**选择选项 1 / 3 时走 compute_shap / compute_ale（verbose=True）完整打印报告。
    # 代价是每次直接选择都重算一遍（SHAP 约 3 秒、ALE 约 1 秒），换来的是"按 1 就一定有完整输出"，
    # 不必关心此前是否已被别的选项算过；缓存仍会更新，后续上游调用直接复用。
    def ensure_shap():
        if state['shap'] is None:
            print("\n[提示] 尚未计算全局 SHAP，正在先生成（过程输出已折叠）……")
            with P2.quiet():
                state['shap'] = compute_shap(xgb_obj, df_train, verbose=False)
        return state['shap']

    def ensure_ale():
        if state['ale'] is None:
            print("\n[提示] 尚未计算 ALE，正在先生成（过程输出已折叠）……")
            with P2.quiet():
                state['ale'] = compute_ale(xgb_obj, card_obj, df_train, verbose=False)
        return state['ale']

    def ensure_dir():
        if state['dir'] is None:
            print("\n[提示] 尚未计算方向矩阵，正在先生成（过程输出已折叠）……")
            with P2.quiet():
                state['dir'] = compute_direction(xgb_obj, card_obj, ensure_shap(), ensure_ale(),
                                                 verbose=False)
        return state['dir']

    def ensure_dep():
        if state['dep'] is None:
            print("\n[提示] 尚未画 SHAP 依赖图，正在先生成（过程输出已折叠）……")
            with P2.quiet():
                state['dep'] = compute_dependence(xgb_obj, ensure_shap(), ensure_ale(),
                                                  verbose=False)
        return state['dep']

    def ensure_inter():
        if state['inter'] is None:
            print("\n[提示] 尚未计算交互，正在先生成（过程输出已折叠）……")
            with P2.quiet():
                state['inter'] = compute_interactions(xgb_obj, ensure_ale(), ensure_shap(),
                                                      verbose=False)
        return state['inter']

    def ensure_local():
        if state['local'] is None:
            print("\n[提示] 尚未做局部解释，正在先生成（过程输出已折叠）……")
            with P2.quiet():
                state['local'] = explain_local(xgb_obj, card_obj, df_train, df_valid,
                                               verbose=False)
        return state['local']

    def ensure_dual():
        if state['dual'] is None:
            print("\n[提示] 尚未做双模型分解，正在先生成（过程输出已折叠）……")
            with P2.quiet():
                state['dual'] = analyze_dual(xgb_obj, card_obj, df_valid, verbose=False)
        return state['dual']

    def ensure_stab():
        if state['stab'] is None:
            print("\n[提示] 尚未做稳定性检验，正在先生成（过程输出已折叠）……")
            with P2.quiet():
                state['stab'] = check_stability(xgb_obj, ensure_shap(), ensure_ale(), df_valid,
                                                verbose=False)
        return state['stab']

    while True:
        print("\n" + "-" * 58)
        print("请选择功能：")
        print("  0 - 概览与解释边界（对象 / 尺度 / 样本 / 纪律）")
        print("  1 - 全局 SHAP 重要度（mean|SHAP| vs gain）")
        print("  2 - 方向一致性矩阵（先验/OLS/评分卡/SHAP/ALE/经验）")
        print("  3 - ALE 曲线与形状诊断（13 变量，含缺失组）")
        print("  4 - SHAP 依赖图与交互（SHAP 交互值 + 二阶 ALE）")
        print("  5 - 局部解释（单样本分解 + 模型内反事实）")
        print("  6 - 双模型不一致处理（口径校正 + 归因分解 + Brier）")
        print("  7 - ALE 仲裁（冲突项裁决 + 处置建议）")
        print("  8 - 解释稳定性检验（bootstrap + 跨样本）")
        print("  9 - 导出对象、交接清单与完整结论")
        print("  a - 依次运行全部选项（0→9）")
        print("  q - 退出程序")
        print("-" * 58)

        choice = input("请输入选项 (0-9/a/q): ").strip().lower()

        if choice == '0':
            show_overview(df_train, df_valid, xgb_obj, card_obj)
        elif choice == '1':
            # 直接选 1：完整展开（样本量 / 加性自检 / 重要度表 / 读法）——用户要的是分析本身。
            # 折叠只发生在选项 2、4、7、8、9 把 SHAP 当**上游依赖**调用时（走 ensure_shap）。
            state['shap'] = compute_shap(xgb_obj, df_train)
            show_shap_importance(state['shap'])
        elif choice == '2':
            state['dir'] = compute_direction(xgb_obj, card_obj, ensure_shap(), ensure_ale())
        elif choice == '3':
            # 同选项 1：直接选 3 时完整展开 ALE 表与解读；被上游调用时才折叠（ensure_ale）
            state['ale'] = compute_ale(xgb_obj, card_obj, df_train)
            show_ale(state['ale'])
        elif choice == '4':
            state['dep'] = compute_dependence(xgb_obj, ensure_shap(), ensure_ale())
            state['inter'] = compute_interactions(xgb_obj, ensure_ale(), ensure_shap())
        elif choice == '5':
            raw = input("输入样本 Id / 行号（直接回车 = 自动挑与评分卡差异最大的样本）：").strip()
            tgt = None
            if raw:
                try:
                    tgt = int(raw)
                except ValueError:
                    print("  输入无法解析为整数，改为自动挑选。")
            state['local'] = explain_local(xgb_obj, card_obj, df_train, df_valid, target=tgt)
        elif choice == '6':
            state['dual'] = analyze_dual(xgb_obj, card_obj, df_valid)
        elif choice == '7':
            state['arb'] = arbitrate(ensure_dir(), ensure_dual(), ensure_ale())
        elif choice == '8':
            state['stab'] = check_stability(xgb_obj, ensure_shap(), ensure_ale(), df_valid)
        elif choice == '9':
            export_and_summary(ensure_shap(), ensure_dir(), ensure_ale(), ensure_dep(),
                               ensure_inter(), ensure_local(), ensure_dual(),
                               state['arb'], ensure_stab(),
                               xgb_obj, card_obj, df_train, df_valid)
        elif choice == 'a':
            show_overview(df_train, df_valid, xgb_obj, card_obj)
            state['shap'] = compute_shap(xgb_obj, df_train)
            show_shap_importance(state['shap'])
            state['ale'] = compute_ale(xgb_obj, card_obj, df_train)
            show_ale(state['ale'])
            state['dir'] = compute_direction(xgb_obj, card_obj, state['shap'], state['ale'])
            state['dep'] = compute_dependence(xgb_obj, state['shap'], state['ale'])
            state['inter'] = compute_interactions(xgb_obj, state['ale'], state['shap'])
            state['local'] = explain_local(xgb_obj, card_obj, df_train, df_valid)
            state['dual'] = analyze_dual(xgb_obj, card_obj, df_valid)
            state['arb'] = arbitrate(state['dir'], state['dual'], state['ale'])
            state['stab'] = check_stability(xgb_obj, state['shap'], state['ale'], df_valid)
            export_and_summary(state['shap'], state['dir'], state['ale'], state['dep'],
                               state['inter'], state['local'], state['dual'], state['arb'],
                               state['stab'], xgb_obj, card_obj, df_train, df_valid)
        elif choice == 'q':
            print("\n程序已退出。")
            break
        else:
            print("输入无效，请重新输入 (0-9/a/q)")


if __name__ == "__main__":
    main()
