"""
第二部分：数据准备与探索性分析
信用风控双模型框架 —— XGBoost 预测评分 + 倾向得分加权因果推断

项目定位：
  本项目构建"信用风控双模型框架"，同时回答两个问题：
    ① 预测谁违约      → 第三部分（OLS + WOE/IV + 逻辑回归评分卡）、第四部分（XGBoost + KS/AUC/PSI）
    ② 干预是否有效    → 第六部分（倾向得分加权 + 固定效应 + 提额策略效应）、第七部分（模拟 A/B 实验）
  本文件对应文档"第二部分 数据准备与探索性分析"，是整个框架共同的数据地基。

  数据探索必须同时服务于两条建模路线，因此每一步都标注了它会如何影响后续环节：
    · 缺失/异常处理规则  → 既影响 OLS/评分卡（对异常值敏感），也影响 XGBoost（对缺失原生容忍）
    · 分箱违约率 + IV 粗筛 → 直接为第三部分 WOE/IV 评分卡提供候选变量与分箱思路
    · PSI / KS 分布一致性 → 为第四部分的模型监控指标（PSI）预留接口
    · 目标基准违约率 p0   → 为第七部分 A/B 实验的样本量估算提供基准率

数据集：Kaggle Give Me Some Credit
  cs-training.csv     150,000 × 11 + Id，含标签 SeriousDlqin2yrs
  cs-test.csv         101,503 × 11 + Id，Kaggle 公开版本中标签列全为空
                      （无法评估，仅用于分布一致性检查与最终预测输出）
  Data Dictionary.xls 变量说明（内容已内置为 DATA_DICT，无需再读 Excel）

  ⚠ 因 cs-test 无违约标签，选项 8 已在原训练集内部按标签分层划分出
    70% 建模训练集 + 30% 内部测试集（固定随机种子），第四部分 XGBoost
    的 KS / AUC / PSI 等评估指标全部在带标签的内部测试集上计算。

探索流程（交互菜单）：
  0  数据加载与数据字典（基础信息 / 变量分类 / 变量说明）
  1  目标变量分布与类别不平衡
  2  缺失值诊断（缺失率 / 缺失模式 / MCAR 检验）
  3  描述性统计与单变量分布
  4  数据质量问题诊断（特殊编码 / 异常值 / 可疑取值）
  5  相关性分析与多重共线性
  6  变量-目标初步关系（分箱违约率 / 单调性 / IV 粗筛）
  7  训练集 vs 测试集分布一致性（PSI / KS）
  8  数据清洗与建模数据集输出（含 70/30 分层划分）
  9  完整探索结论摘要

工具库：pandas、numpy、scipy、matplotlib（惰性加载：只有真正出图时才导入）
"""

import contextlib
import io
import os
import textwrap
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')

# ─────────────────── 全局配置 ───────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

# ── 输出目录布局 ──
# 一级目录 = 本脚本的文件名；二级目录按产物类型分为 图像 / 表格 / 数据。
# data/ 存放本部分导出的建模数据集，第三部分按同一路径只读消费（保证单一数据源）。
SCRIPT_NAME = 'exploratory analysis'
SCRIPT_OUT_DIR = os.path.join(OUTPUT_DIR, SCRIPT_NAME)
FIGURE_DIR = os.path.join(SCRIPT_OUT_DIR, 'figs')      # 图像
TABLE_DIR = os.path.join(SCRIPT_OUT_DIR, 'tables')     # 表格
DATA_DIR = os.path.join(SCRIPT_OUT_DIR, 'data')        # 建模数据集（下游只读）

TRAIN_FILE = 'cs-training.csv'
TEST_FILE = 'cs-test.csv'
# 数据文件可能直接放在脚本同级目录，也可能放在名为 1 / data 的子目录
DATA_DIR_CANDIDATES = ['.', '1', 'data']

SAVE_FIGURES = True    # 是否把图同时保存到 <output>/exploratory analysis/figs/（便于撰写报告）
SHOW_FIGURES = True    # 是否调用 plt.show() 弹窗；quiet() 静默块内自动跳过
SAVE_TABLES = False     # 是否把关键表格保存为 CSV（便于撰写报告）
SAVE_DPI = 120
ALPHA = 0.05           # 显著性水平

# ── 训练集内部划分 ──
# cs-test.csv 的 SeriousDlqin2yrs 全为空（无违约标签），无法用于模型评估；
# 因此第四部分训练 XGBoost 时，从原训练集中分层划出一部分作为"内部测试集"。
VALID_RATIO = 0.30     # 内部测试集占比（即 70% 建模训练 / 30% 内部测试）
SPLIT_SEED = 42        # 分层抽样随机种子，固定以保证划分可复现

TARGET = 'SeriousDlqin2yrs'
ID_COL = 'Id'

# ── 变量分类 ──
# 连续型：取值区间连续，线性模型可直接纳入（注意分布右偏，建议对数/分箱处理）
CONTINUOUS_COLS = [
    'RevolvingUtilizationOfUnsecuredLines',
    'age',
    'DebtRatio',
    'MonthlyIncome',
]
# 计数/离散型：取值非负整数，以"次数""个数"计量
COUNT_COLS = [
    'NumberOfTime30-59DaysPastDueNotWorse',
    'NumberOfTime60-89DaysPastDueNotWorse',
    'NumberOfTimes90DaysLate',
    'NumberOfOpenCreditLinesAndLoans',
    'NumberRealEstateLoansOrLines',
    'NumberOfDependents',
]
# 三个"逾期次数"变量共享同一套特殊编码（96 / 98），需单独识别
LATE_COLS = [
    'NumberOfTime30-59DaysPastDueNotWorse',
    'NumberOfTime60-89DaysPastDueNotWorse',
    'NumberOfTimes90DaysLate',
]
FEATURE_COLS = CONTINUOUS_COLS + COUNT_COLS
MISSING_COLS = ['MonthlyIncome', 'NumberOfDependents']

# ── 数据字典（源自 Data Dictionary.xls） ──
DATA_DICT = {
    'SeriousDlqin2yrs': ('标签', '目标变量：未来两年内是否发生 90 天及以上逾期（1=违约/坏客户，0=正常/好客户）'),
    'RevolvingUtilizationOfUnsecuredLines': (
        '连续', '非担保额度使用率 = 信用卡与个人信贷额度余额 ÷ 总额度（不含房贷及车贷等分期贷款）。'
                '理论上应落在 [0,1]，实际存在大量 >1 的越界值'),
    'age': ('连续', '借款人年龄（年）'),
    'NumberOfTime30-59DaysPastDueNotWorse': ('计数', '近两年内逾期 30-59 天但未更严重的次数'),
    'DebtRatio': ('连续', '负债率 = 月债务支出（含赡养费、生活成本）÷ 月总收入。'
                          '当收入缺失时该值常出现极端异常'),
    'MonthlyIncome': ('连续', '月收入（美元）。缺失率约 20%，为全表最高'),
    'NumberOfOpenCreditLinesAndLoans': ('计数', '未结清的贷款（车贷、房贷等分期贷）与信用额度（信用卡）总数'),
    'NumberOfTimes90DaysLate': ('计数', '逾期 90 天及以上的次数'),
    'NumberRealEstateLoansOrLines': ('计数', '房地产贷款与房产净值信贷额度（HELOC）数量'),
    'NumberOfTime60-89DaysPastDueNotWorse': ('计数', '近两年内逾期 60-89 天但未更严重的次数'),
    'NumberOfDependents': ('计数', '家庭受抚养人数（不含借款人本人，含配偶、子女等）'),
}

# ── 中文变量名（用于图表与报告） ──
VAR_CN = {
    'SeriousDlqin2yrs': '是否违约',
    'RevolvingUtilizationOfUnsecuredLines': '额度使用率',
    'age': '年龄',
    'NumberOfTime30-59DaysPastDueNotWorse': '逾期30-59天次数',
    'DebtRatio': '负债率',
    'MonthlyIncome': '月收入',
    'NumberOfOpenCreditLinesAndLoans': '信贷账户数',
    'NumberOfTimes90DaysLate': '逾期90天以上次数',
    'NumberRealEstateLoansOrLines': '房地产贷款数',
    'NumberOfTime60-89DaysPastDueNotWorse': '逾期60-89天次数',
    'NumberOfDependents': '受抚养人数',
}

# ── 清洗阈值（上限均按业务约束或训练集分位数确定，全部只在训练集上估计） ──
LATE_CAP = 96            # 逾期次数特殊编码 96/98 → 统一截断为 96，保留"极度严重"的语义
RU_CAP = 1.0             # 额度使用率理论上限
DEPENDENTS_CAP = 10      # 受抚养人数业务上限（原始最大值为 20）
AGE_MIN_REASONABLE = 18  # 信用卡申请人法定最小年龄，age=0 明显为数据错误

# ── matplotlib 惰性加载 ──
# 绘图库只在**真正要出图**时才导入。原因：下游脚本（第三、四部分）会用 importlib
# 复用本模块的常量与工具函数，若这里在模块级 import matplotlib.pyplot，那么下游任何一次
# "调用上游"都会被迫加载绘图库（约 2 秒；无显示环境下可能报错；还可能选中 GUI 后端）。
_PLT = None


def _get_plt():
    """返回 pyplot：首次调用时才导入 matplotlib，并统一设置中文字体"""
    global _PLT
    if _PLT is None:
        import matplotlib.pyplot as _plt_mod
        _plt_mod.rcParams['font.sans-serif'] = ['SimHei']
        _plt_mod.rcParams['axes.unicode_minus'] = False
        _PLT = _plt_mod
    return _PLT


class _LazyPyplot:
    """
    pyplot 的惰性代理：模块导入阶段完全不触碰 matplotlib，
    只有真正访问 plt.xxx（如 plt.subplots / plt.show）时才触发导入。

    好处是本文件里所有 `plt.xxx` 调用点无需改动，下游脚本也可直接复用本代理。
    """

    def __getattr__(self, name):
        return getattr(_get_plt(), name)

    def __repr__(self):
        return ('<matplotlib.pyplot 惰性代理：尚未导入>'
                if _PLT is None else repr(_PLT))


plt = _LazyPyplot()


# ─────────────────── 通用工具函数 ───────────────────

def _resolve_data_file(filename):
    """在若干候选目录中定位数据文件，兼容数据放在子目录的情况"""
    for d in DATA_DIR_CANDIDATES:
        p = os.path.normpath(os.path.join(BASE_DIR, d, filename))
        if os.path.exists(p):
            return p
    searched = [os.path.normpath(os.path.join(BASE_DIR, d, filename)) for d in DATA_DIR_CANDIDATES]
    raise FileNotFoundError(
        f"未找到数据文件 {filename}，已搜索以下路径：\n  " + "\n  ".join(searched)
    )


def _ensure_dirs(sub=None):
    """确保输出目录存在（figs / tables / data 三个二级目录随用随建）"""
    for d in ([sub] if sub else [FIGURE_DIR, TABLE_DIR, DATA_DIR]):
        os.makedirs(d, exist_ok=True)


# ── 静默模式（供下游"自动补算前置步骤"使用）──
# 场景：用户选了选项 5，但选项 4 的结果还没算过 —— 脚本会自动补算 4。
# 用户要的是 5 的结论，而不是 4 的过程输出，也不希望中途弹出 4 的图窗。
# 用 quiet() 包住这段隐式补算即可：期间 print 被丢弃、plt.show() 被跳过。
_QUIET_DEPTH = 0


@contextlib.contextmanager
def quiet():
    """
    静默上下文：屏蔽 print（stdout 重定向到缓冲），并让本模块的 _finish_figure
    跳过 plt.show()、改为直接关闭图对象（不显示时若也不关闭，图对象会一直堆积）。

    只应用于"某选项需要前置步骤结果、于是自动补算前置步骤"的场景；
    用户显式选择的选项**不要**包进来，否则会把它要看的输出一起吞掉。
    支持嵌套（内部用计数器），因此下游可以放心地层层包裹。
    """
    global _QUIET_DEPTH
    _QUIET_DEPTH += 1
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        _QUIET_DEPTH -= 1


def _finish_figure(fig, filename, out_dir=None):
    """
    图统一收尾：可选保存 + 展示。

    out_dir 允许下游脚本把图写进自己的 figs/（如第三部分），
    既复用同一套收尾逻辑，又不与本部分的图混在同一目录。
    静默模式（quiet()）下只保存、不弹窗，并关闭图对象。
    """
    if SAVE_FIGURES:
        target = out_dir or FIGURE_DIR
        os.makedirs(target, exist_ok=True)
        path = os.path.join(target, filename)
        fig.savefig(path, dpi=SAVE_DPI, bbox_inches='tight')
        print(f"  [图已保存] {path}")
    if _QUIET_DEPTH == 0:
        _get_plt().show()
    else:
        _get_plt().close(fig)


def _save_table(df_table, filename):
    """关键表格落盘（CSV，UTF-8-SIG 保证 Excel 中文不乱码）"""
    if SAVE_TABLES:
        _ensure_dirs(TABLE_DIR)
        path = os.path.join(TABLE_DIR, filename)
        df_table.to_csv(path, encoding='utf-8-sig')
        print(f"  [表已保存] {path}")


def _hr(title, width=68):
    """统一的分节标题"""
    print("\n" + "=" * width)
    print(f"【{title}】")
    print("=" * width)


def _summary_stats(s):
    """单个数值序列的偏度/峰度/异常值统计"""
    s = s.dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((s < lo) | (s > hi)).sum())
    return {
        'count': len(s),
        'mean': s.mean(),
        'std': s.std(),
        'min': s.min(),
        'p25': q1,
        'median': s.median(),
        'p75': q3,
        'max': s.max(),
        'skew': s.skew(),
        'kurt': s.kurt(),
        'iqr_outliers': n_out,
        'iqr_outlier_pct': n_out / len(s) * 100,
    }


def _point_biserial(x, y):
    """点二列相关：连续变量 x 与 0/1 目标 y 的 Pearson 相关（等价于两样本 t 检验的方向）"""
    d = pd.DataFrame({'x': x, 'y': y}).dropna()
    if d['x'].nunique() < 2:
        return np.nan
    r, p = stats.pearsonr(d['x'], d['y'])
    return r, p


def _cohens_d(x, y):
    """违约组 vs 正常组的标准化均值差异（效应量），用于判断变量区分能力"""
    d = pd.DataFrame({'x': x, 'y': y}).dropna()
    g1 = d.loc[d['y'] == 1, 'x']
    g0 = d.loc[d['y'] == 0, 'x']
    if len(g1) < 2 or len(g0) < 2:
        return np.nan
    n1, n0 = len(g1), len(g0)
    s1, s0 = g1.var(ddof=1), g0.var(ddof=1)
    sp = np.sqrt(((n1 - 1) * s1 + (n0 - 1) * s0) / (n1 + n0 - 2))
    if sp == 0:
        return np.nan
    return (g1.mean() - g0.mean()) / sp


def _freq_edges(s, n_bins=10):
    """
    按累计频率在**实际取值**上确定分箱切点。

    为什么不用 pd.qcut：
      本数据集的计数型变量高度零膨胀（如逾期60-89天次数有 94% 取值为 0），
      直接用 qcut 时多个分位点会落回同一个取值，duplicates='drop' 后
      分箱数塌缩到 1~2 箱，IV 被严重低估甚至算成 0。
      改为"在排序后的取值上按累计频率切分"，可保证零膨胀变量也能得到合理分箱。

    返回：切点数组（含 -inf / +inf），若取值种类过少（无需分箱）则返回 None。
    """
    s = pd.Series(s).dropna()
    if s.empty or s.nunique() < 2:
        return None
    vc = s.value_counts().sort_index()
    if len(vc) <= n_bins:
        return None                      # 取值种类少 → 直接按取值分箱
    cum = vc.cumsum().values / vc.sum()
    cuts = []
    for k in range(1, n_bins):
        idx = int(np.searchsorted(cum, k / n_bins))
        cuts.append(vc.index[min(idx, len(vc) - 1)])
    cuts = sorted(set(float(c) for c in cuts))
    if not cuts:
        return None
    edges = np.unique(np.array([-np.inf] + cuts + [np.inf], dtype=float))
    return edges if len(edges) >= 3 else None


def _equal_freq_bins(x, n_bins=10):
    """等频分箱标签；取值种类少或无法切分时退化为按取值分组"""
    s = pd.Series(x)
    edges = _freq_edges(s, n_bins)
    if edges is None:
        return s
    return pd.cut(s, bins=edges, include_lowest=True)


def _merge_zero_bad_bins(g):
    """
    把"违约数 = 0"的箱与相邻箱合并，直到所有箱违约数 > 0。

    策略（评分卡行业标准）：
      · 零违约箱若在序列中间，优先与样本数更少的相邻箱合并；
      · 若在首端，与右侧相邻箱合并；
      · 若在末端，与左侧相邻箱合并；
      · 迭代执行，直到无零违约箱或只剩 1 箱。

    参数:
      g : DataFrame，index 为分箱标签，含 '样本数' / '违约数' 两列

    返回:
      (合并后的 g, 是否发生合并的 bool)
    """
    g = g.copy()
    merged = False
    while len(g) > 1:
        zero_mask = g['违约数'] == 0
        if not zero_mask.any():
            break
        pos = int(np.argmax(zero_mask.values))
        idx = g.index[pos]

        if pos == 0:
            partner_pos = 1
        elif pos == len(g) - 1:
            partner_pos = pos - 1
        else:
            left_n = g['样本数'].iloc[pos - 1]
            right_n = g['样本数'].iloc[pos + 1]
            partner_pos = pos - 1 if left_n <= right_n else pos + 1
        partner_idx = g.index[partner_pos]

        new_count = int(g.loc[idx, '样本数'] + g.loc[partner_idx, '样本数'])
        new_bad = int(g.loc[idx, '违约数'] + g.loc[partner_idx, '违约数'])
        new_label = f"{min(str(idx), str(partner_idx))} ∪ {max(str(idx), str(partner_idx))}"

        keep_order = sorted([pos, partner_pos])
        g = g.drop([idx, partner_idx])
        insert_at = keep_order[0]
        g = pd.concat([
            g.iloc[:insert_at],
            pd.DataFrame({'样本数': [new_count], '违约数': [new_bad]}, index=[new_label]),
            g.iloc[insert_at:]
        ])
        merged = True

    return g, merged


def _woe_iv_table(x, y, n_bins=10, eps=1e-6, smooth='laplace',
                  min_bin_pct=0.0, merge_zero_bad=True):
    """
    粗分箱的 WoE / IV 计算表。

    WoE_i = ln( 好客户占比_i / 坏客户占比_i )
    IV    = Σ (好客户占比_i − 坏客户占比_i) · WoE_i

    ── 平滑策略（smooth 参数）──
      'laplace'（默认）: 拉普拉斯平滑，所有箱加 1 伪计数。
                          对零违约箱、零好客户箱均稳健，且不会虚高 WoE。
      'clip'          : 旧版行为，仅对占比 clip(eps)。
                          零违约箱会得到极大 WoE，IV 虚高，仅保留兼容性。
      'none'          : 不做平滑，出现零占比直接返回 NaN（最保守）。

    ── 零违约箱合并（merge_zero_bad）──
      为 True 时，自动把"违约数 = 0"的箱与相邻的"违约数 > 0"箱合并，
      从根本上消除零占比问题，再计算 WoE。这是评分卡行业的标准做法。

    ── 最小箱占比（min_bin_pct）──
      若 > 0，合并后仍存在样本占比低于此值的箱，会在返回表中加标志列
      'is_sparse'，由调用方决定是否进一步合并。

    参数:
      x, y           : 变量与 0/1 标签
      n_bins         : 等频分箱目标箱数
      eps            : 'clip' 模式下的平滑下界
      smooth         : 平滑策略，见上
      min_bin_pct    : 最小箱占比阈值（0 = 不检查）
      merge_zero_bad : 是否自动合并零违约箱

    返回:
      (分箱表 DataFrame, 总 IV, 单调性 Spearman ρ)
      任何一步失败 → (None, np.nan, np.nan)
    """
    d = pd.DataFrame({'x': pd.Series(np.asarray(x)), 'y': pd.Series(np.asarray(y))}).dropna()
    d = d.reset_index(drop=True)
    if d.empty or d['y'].nunique() < 2:
        return None, np.nan, np.nan

    d['bin'] = _equal_freq_bins(d['x'], n_bins)

    # ── 第 1 步：初步分箱统计 ──
    g = d.groupby('bin', observed=True)['y'].agg(['count', 'sum'])
    g.columns = ['样本数', '违约数']
    g = g[g['样本数'] > 0]
    if g.empty:
        return None, np.nan, np.nan

    n_bad_total = int(g['违约数'].sum())
    n_good_total = int(g['样本数'].sum() - n_bad_total)
    if n_bad_total == 0 or n_good_total == 0:
        return None, np.nan, np.nan

    # ── 第 2 步：零违约箱合并（从根源消除零占比）──
    merged_flag = False
    if merge_zero_bad:
        g, merged_flag = _merge_zero_bad_bins(g)

    # ── 第 3 步：占比 + 平滑 ──
    if smooth == 'clip':
        dist_bad = (g['违约数'] / n_bad_total).clip(lower=eps)
        dist_good = (g['样本数'] - g['违约数']).div(n_good_total).clip(lower=eps)
    elif smooth == 'none':
        dist_bad = g['违约数'] / n_bad_total
        dist_good = (g['样本数'] - g['违约数']) / n_good_total
        if (dist_bad <= 0).any() or (dist_good <= 0).any():
            return None, np.nan, np.nan
    else:
        # 默认 'laplace'：对所有箱的好、坏计数各加 1
        bad_s = g['违约数'] + 1.0
        good_s = (g['样本数'] - g['违约数']) + 1.0
        dist_bad = bad_s / bad_s.sum()
        dist_good = good_s / good_s.sum()

    woe = np.log(dist_good / dist_bad)
    iv_i = (dist_good - dist_bad) * woe

    # ── 第 4 步：组装分箱表 ──
    tab = pd.DataFrame({
        '分箱': [str(i) for i in g.index],
        '样本数': g['样本数'].values,
        '样本占比': g['样本数'].values / g['样本数'].sum(),
        '违约数': g['违约数'].values,
        '违约率': g['违约数'].values / g['样本数'].values,
        '好客户占比': dist_good.values,
        '坏客户占比': dist_bad.values,
        'WoE': woe.values,
        'IV贡献': iv_i.values,
    })
    tab['累计IV'] = tab['IV贡献'].cumsum()
    tab['is_sparse'] = (tab['样本占比'] < min_bin_pct) if min_bin_pct > 0 else False
    iv_total = float(iv_i.sum())

    # ── 第 5 步：单调性 ──
    rate_gap = tab['违约率'].values
    if len(rate_gap) >= 3 and np.std(rate_gap) > 0:
        rho, _ = stats.spearmanr(np.arange(len(rate_gap)), rate_gap)
        rho = float(rho) if rho == rho else np.nan
    else:
        rho = np.nan

    # 附加元信息供调用方判断
    tab.attrs['merged_zero_bad'] = merged_flag
    tab.attrs['smooth'] = smooth
    tab.attrs['n_bins_effective'] = len(tab)

    return tab, iv_total, rho


def _iv_strength(iv):
    """IV 强度分级（信用评分卡通用经验标准）"""
    if iv != iv:
        return '无法计算'
    if iv < 0.02:
        return '无预测力'
    if iv < 0.1:
        return '弱'
    if iv < 0.3:
        return '中等'
    if iv < 0.5:
        return '强'
    return '极强'


# ─────────────────── 数据加载 ───────────────────

def load_data(verbose=True):
    """
    加载训练集与测试集。

    - 第一列（Kaggle 导出的 Unnamed: 0）为行号，作为索引读取
    - cs-test.csv 的 SeriousDlqin2yrs 全为空，无法评估，仅用于分布一致性检查
    """
    train_path = _resolve_data_file(TRAIN_FILE)
    test_path = _resolve_data_file(TEST_FILE)

    df_train = pd.read_csv(train_path, index_col=0)
    df_test = pd.read_csv(test_path, index_col=0)
    df_train.index.name = ID_COL
    df_test.index.name = ID_COL

    if verbose:
        print("数据加载成功！")
        print(f"  训练集: {os.path.relpath(train_path, BASE_DIR)}  →  {df_train.shape}")
        print(f"  测试集: {os.path.relpath(test_path, BASE_DIR)}  →  {df_test.shape}")
        n_na_target = int(df_test[TARGET].isna().sum())
        if n_na_target == len(df_test):
            print(f"  ⚠ 测试集标签列 {TARGET} 全部为空（Kaggle 公开版未提供真值），")
            print("    因此本部分只用测试集做「分布一致性」检查与最终预测输出；")
            print("    模型评估所需的测试数据由选项 8 在训练集内部")
            print("    分层划分（70% 建模训练 / 30% 内部测试）得到。")
    return df_train, df_test

#
# ─────────────────── 清洗规则（训练集估计 → 全量应用） ───────────────────

def fit_cleaning_params(df_train):
    """
    在训练集上估计清洗参数。测试集严禁参与估计，避免信息泄露。
    返回参数字典，供 apply_cleaning() 使用。
    """
    return {
        'age_median': float(df_train['age'].where(df_train['age'] >= AGE_MIN_REASONABLE).median()),
        'income_median': float(df_train['MonthlyIncome'].where(df_train['MonthlyIncome'] > 0).median()),
        'dependents_median': float(df_train['NumberOfDependents'].median()),
        'debt_ratio_cap': float(df_train['DebtRatio'].quantile(0.995)),
        'ru_cap': RU_CAP,
        'dependents_cap': DEPENDENTS_CAP,
        'late_cap': LATE_CAP,
    }


def apply_cleaning(df, params, log=None):
    """
    按训练集参数清洗数据。规则与理由：

      1. 逾期次数特殊编码（96/98）：96/98 是"至少 96 次"的特殊标记（全表 269 条），
         直接当连续值会让线性模型严重失真；统一截断为 96 并新增 late_special_flag 保留标识。
      2. age < 18：法定年龄以下不可能是信用卡持有人（仅 1 条，age=0），视为数据错误，
         置空后用训练集中位数填充。
      3. 额度使用率 > 1：理论上限为 1，>1 表示超额/超限（3321 条），
         截断到 1 并新增 RU_over_limit_flag —— 越界本身可能携带风险信息，用标志位保留。
      4. DebtRatio：当 MonthlyIncome 缺失时该比值常出现极端值或恒为 0，标记为不可靠；
         并对右尾（>99.5 分位）截断，防止 OLS 被少数极端值主导。
      5. MonthlyIncome == 0：无法区分"真实零收入"与"未披露"，置空后按中位数填充并加标志位。
      6. NumberOfDependents：缺失用中位数填充，并按业务上限 10 截断（原始最大 20）。
      7. 同时输出 *_fill 插补列与 *_isna 缺失指示列：
         线性模型/评分卡使用插补列；XGBoost 可直接使用原始含缺失列，让树自行学习分裂方向。
    """
    out = df.copy()
    n = len(out)
    changes = {}

    # 1) 逾期次数特殊编码
    special_mask = (out[LATE_COLS] >= LATE_CAP).any(axis=1)
    out['late_special_flag'] = special_mask.astype(int)
    for c in LATE_COLS:
        before = (out[c] > LATE_CAP).sum()
        out[c] = out[c].clip(upper=LATE_CAP)
        if before:
            changes[f'{c} 特殊编码截断'] = int(before)

    # 2) 年龄异常
    bad_age = (out['age'] < AGE_MIN_REASONABLE) | (out['age'] > 100)
    changes['异常年龄置空并插补'] = int(bad_age.sum())
    out['age_isna_flag'] = bad_age.astype(int)
    out.loc[bad_age, 'age'] = np.nan
    out['age'] = out['age'].fillna(params['age_median'])

    # 3) 额度使用率越界
    out['RU_over_limit_flag'] = (out['RevolvingUtilizationOfUnsecuredLines'] > params['ru_cap']).astype(int)
    changes['额度使用率截断到1'] = int((out['RevolvingUtilizationOfUnsecuredLines'] > params['ru_cap']).sum())
    out['RevolvingUtilizationOfUnsecuredLines'] = out['RevolvingUtilizationOfUnsecuredLines'].clip(
        lower=0, upper=params['ru_cap'])

    # 4) 负债率
    out['DebtRatio_unreliable_flag'] = (
        (out['DebtRatio'] == 0) & (out['MonthlyIncome'].isna())
    ).astype(int)
    changes['债务率右尾截断'] = int((out['DebtRatio'] > params['debt_ratio_cap']).sum())
    out['DebtRatio'] = out['DebtRatio'].clip(lower=0, upper=params['debt_ratio_cap'])

    # 5) 收入
    out['Income_isna_flag'] = out['MonthlyIncome'].isna().astype(int)
    out['Income_is_zero_flag'] = (out['MonthlyIncome'] == 0).astype(int)
    changes['收入缺失'] = int(out['MonthlyIncome'].isna().sum())
    changes['收入为0（视为未披露）'] = int((out['MonthlyIncome'] == 0).sum())
    income_clean = out['MonthlyIncome'].where(out['MonthlyIncome'] > 0)
    out['MonthlyIncome_fill'] = income_clean.fillna(params['income_median'])

    # 6) 受抚养人数
    out['Dependents_isna_flag'] = out['NumberOfDependents'].isna().astype(int)
    changes['受抚养人缺失'] = int(out['NumberOfDependents'].isna().sum())
    changes['受抚养人截断到10'] = int((out['NumberOfDependents'] > params['dependents_cap']).sum())
    out['NumberOfDependents_fill'] = out['NumberOfDependents'].clip(
        upper=params['dependents_cap']).fillna(params['dependents_median'])

    if log is not None:
        log.update(changes)
    return out


def get_cleaned(df_train, df_test=None):
    """
    统一入口：用训练集参数清洗，返回清洗后的 (df_train_clean, df_test_clean)。
    供本文件其他选项与后续部分复用，保证全流程规则一致。
    """
    params = fit_cleaning_params(df_train)
    train_clean = apply_cleaning(df_train, params)
    if df_test is None:
        return train_clean, None, params
    test_clean = apply_cleaning(df_test, params)
    return train_clean, test_clean, params


def get_model_feature_cols():
    """下游建模使用的变量清单（移除标签与辅助标志位，含插补列）"""
    cols = list(FEATURE_COLS)
    cols_extra = [
        'MonthlyIncome_fill', 'NumberOfDependents_fill',
        'late_special_flag', 'RU_over_limit_flag',
    ]
    return cols + cols_extra


def _stratified_split(df, valid_ratio=VALID_RATIO, seed=SPLIT_SEED):
    """
    在带标签的训练集内部做分层随机划分，返回 (建模训练集, 内部测试集)。

    为什么需要这一步：
      cs-test.csv 的 SeriousDlqin2yrs 全为空（Kaggle 公开版未提供真值），
      无法用于计算 KS / AUC 等评估指标；因此训练 XGBoost（第四部分）时，
      必须从原训练集中划出一部分作为"内部测试集"，在带标签数据上完成评估。

    划分细节：
      · 分层（按 SeriousDlqin2yrs）保证两份数据违约率一致，
        避免随机波动导致内部测试集好坏比失真；
      · 固定 seed 保证划分可复现，第三/四部分加载同一批导出 CSV 即可对齐结果；
      · 划分发生在"清洗之前"的原始数据上 —— 清洗参数只允许在 70% 建模训练集上
        估计，再应用到内部测试集与无标签测试集，防止信息泄露。
    """
    rng = np.random.default_rng(seed)
    y = df[TARGET].values
    train_mask = np.zeros(len(df), dtype=bool)
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        rng.shuffle(idx)
        n_valid = int(round(len(idx) * valid_ratio))
        train_mask[idx[n_valid:]] = True
    df_mtrain = df.iloc[np.flatnonzero(train_mask)]
    df_valid = df.iloc[np.flatnonzero(~train_mask)]
    return df_mtrain, df_valid


# ─────────────────── 选项 0：数据加载与数据字典 ───────────────────

def show_dataset_overview(df_train, df_test):
    """选项0：展示数据规模、字段类型与数据字典，明确变量角色划分"""
    _hr("数据集基本信息")
    info_df = pd.DataFrame({
        '列名': df_train.columns,
        '中文名': [VAR_CN.get(c, c) for c in df_train.columns],
        '数据类型': [str(t) for t in df_train.dtypes.values],
        '训练集非空': df_train.count().values,
        '训练集缺失': df_train.isna().sum().values,
        '唯一值数': [df_train[c].nunique() for c in df_train.columns],
    })
    print(info_df.to_string(index=False))
    print(f"\n  训练集行数: {len(df_train)}    测试集行数: {len(df_test)}")
    print(f"  字段数（不含 Id）: {len(df_train.columns)}")
    print(f"  内存占用: 训练集 {df_train.memory_usage(deep=True).sum() / 1024 ** 2:.1f} MB，"
          f"测试集 {df_test.memory_usage(deep=True).sum() / 1024 ** 2:.1f} MB")

    _hr("数据字典（源自 Data Dictionary.xls）")
    dict_df = pd.DataFrame(
        [(k, VAR_CN.get(k, k), v[0], v[1]) for k, v in DATA_DICT.items()],
        columns=['变量名', '中文名', '类型', '含义']
    )
    for _, row in dict_df.iterrows():
        print(f"  · {row['变量名']}  [{row['类型']}]  {row['中文名']}")
        # 说明文字较长时按宽度折行输出，避免终端横向溢出
        for line in textwrap.wrap(str(row['含义']), width=58):
            print(f"      {line}")

    _hr("变量角色划分（决定后续建模路线）")
    print(f"  标签 (y)          : {TARGET}")
    print(f"  连续型特征 (4)    : {', '.join(CONTINUOUS_COLS)}")
    print(f"  计数型特征 (6)    : {', '.join(COUNT_COLS)}")
    print(f"  含缺失的特征 (2)  : {', '.join(MISSING_COLS)}")
    print(f"  特殊编码特征 (3)  : {', '.join(LATE_COLS)}  （96/98 为特殊值）")
    print("""
  ── 变量类型对建模的影响 ──
    连续型：分布严重右偏（额度使用率、负债率、收入），
            线性模型需对数变换/分箱，树模型可直接使用
    计数型：大部分样本为 0（零膨胀），适合分箱或保留原值
    标签  ：二分类且极度不平衡（见选项 1），评估指标须用 AUC/KS 而非准确率

  ── 关于因果推断部分的提示 ──
    本数据集为"截面数据"，不含"是否提额"的处理变量，也无时间维度。
    因此第六部分（倾向得分加权 + 提额策略效应）需要在后续阶段
    基于业务规则构造处理变量 D（如按额度使用率/收入划分提额组）并说明其识别假设，
    本部分先行记录这一数据约束，避免后续误用。
    识别策略建议：
      ① 主方法：倾向得分加权（PSM/IPW），估计 ATE；
      ② 补充方法：分段回归（segmented regression），
         当 D 按某连续变量的阈值构造时，可估计阈值处的 LATE，
         并探索异质性处理效应（HTE）。
""")
    _save_table(dict_df, 'table_data_dictionary.csv')


# ─────────────────── 选项 1：目标变量分布与类别不平衡 ───────────────────

def show_target_distribution(df_train):
    """选项1：分析标签分布、类别不平衡，并给出基准违约率与朴素基线"""
    y = df_train[TARGET]
    n = len(y)
    n_bad = int(y.sum())
    n_good = n - n_bad
    bad_rate = n_bad / n

    _hr("目标变量 SeriousDlqin2yrs 分布")
    print(f"  样本总数      : {n:,}")
    print(f"  好客户 (0)    : {n_good:,}  ({n_good / n * 100:.2f}%)")
    print(f"  坏客户 (1)    : {n_bad:,}  ({n_bad / n * 100:.2f}%)")
    print(f"  基准违约率 p0 : {bad_rate:.6f}")
    print(f"  好坏比 (0:1)  : {n_good / n_bad:.2f} : 1")

    # 违约率的 95% 置信区间（Wilson 区间，小概率事件比正态近似更稳健）
    z = stats.norm.ppf(1 - ALPHA / 2)
    denom = 1 + z ** 2 / n
    center = (bad_rate + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(bad_rate * (1 - bad_rate) / n + z ** 2 / (4 * n ** 2)) / denom
    ci_lo, ci_hi = center - half, center + half
    print(f"  违约率 95% CI : [{ci_lo * 100:.3f}%, {ci_hi * 100:.3f}%]  (Wilson 区间)")
    print("""
  ── 判定 ──
    违约率 ≈ 6.7%，属于信用风控领域的典型水平（零售信贷通常 3%~10%），
    但类别不平衡比接近 14:1，属于"中度不平衡"。
""")

    _hr("类别不平衡对后续建模的影响")
    acc_naive = max(n_good, n_bad) / n
    print(f"  朴素基线（全部预测为 0）的准确率 = {n_good / n * 100:.2f}%")
    print(f"  → 若只看准确率，一个「什么都不做」的模型就能拿到 {acc_naive * 100:.2f}%，")
    print(f"    因此第四部分必须使用 AUC / KS / Lift 作为主评估指标。")
    print("""
  ── 各部分应对策略 ──
    第三部分 逻辑回归评分卡：
      · WOE 转换对类别不平衡不敏感，可直接在自然分布上估计；
      · 建议保留自然分布 + 调整判别阈值（而非盲目过采样），
        以保持评分卡的概率校准性质（PD 校准是监管要求）。
    第四部分 XGBoost：
      · 使用 scale_pos_weight ≈ 好坏比（约 14）或在交叉验证中调优；
      · 分层抽样 (StratifiedKFold) 保证每折违约率稳定。
    第六、七部分 因果推断与 A/B 实验：
      · 基准违约率 p0 = 6.7% 是 A/B 实验样本量估算的核心输入
        （对照组基线率越低，检测同等相对提升所需样本越大）。
""")

    # ── 可视化 ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    ax = axes[0]
    bars = ax.bar(['好客户 (0)', '坏客户 (1)'], [n_good, n_bad],
                  color=['steelblue', 'coral'], alpha=0.85, edgecolor='black')
    ax.set_yscale('log')
    ax.set_ylabel('样本数（对数刻度）')
    ax.set_title(f'标签分布（不平衡比 {n_good / n_bad:.1f}:1）', fontsize=12)
    for b, v in zip(bars, [n_good, n_bad]):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.1, f'{v:,}\n({v / n * 100:.2f}%)',
                ha='center', va='bottom', fontsize=9)
    ax.set_ylim(top=n_good * 6)
    ax.grid(True, alpha=0.3, axis='y')

    ax = axes[1]
    labs = ['朴素基线\n(全预测为0)', '平衡模型\n(随机猜)', '理论最优\n(全部预测正确)']
    vals = [n_good / n * 100, 50.0, 100.0]
    bars = ax.bar(labs, vals, color=['gray', 'orange', 'green'], alpha=0.8, edgecolor='black')
    ax.set_ylabel('准确率 (%)')
    ax.set_title('准确率指标的误导性', fontsize=12)
    ax.set_ylim(0, 115)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f'{v:.1f}%', ha='center', fontsize=9)
    ax.axhline(50, color='red', linestyle='--', linewidth=1, label='随机水平 50%')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('目标变量分布与类别不平衡', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    _finish_figure(fig, 'fig01_target_distribution.png')

    return bad_rate


# ─────────────────── 选项 2：缺失值诊断 ───────────────────

def show_missing_analysis(df_train, df_test):
    """选项2：缺失率、缺失模式与缺失机制（MAR/MCAR）检验"""
    _hr("缺失值总览（训练集 / 测试集）")
    miss_train = df_train.isna().sum()
    miss_test = df_test.drop(columns=[TARGET], errors='ignore').isna().sum()
    miss_df = pd.DataFrame({
        '训练集缺失数': miss_train,
        '训练集缺失率%': (miss_train / len(df_train) * 100).round(4),
        '测试集缺失数': miss_test,
        '测试集缺失率%': (miss_test / len(df_test) * 100).round(4),
    })
    miss_df = miss_df[miss_df['训练集缺失数'] > 0]
    print(miss_df.to_string())

    total_cells = df_train.shape[0] * df_train.shape[1]
    total_missing = int(miss_train.sum())
    print(f"\n  训练集总缺失单元: {total_missing:,} / {total_cells:,} = {total_missing / total_cells * 100:.2f}%")
    n_complete = int((~df_train.isna().any(axis=1)).sum())
    print(f"  完全无缺失的样本: {n_complete:,} ({n_complete / len(df_train) * 100:.2f}%)")

    _hr("缺失模式（两个含缺失变量交叉）")
    pattern = pd.Series(np.select(
        [
            df_train['MonthlyIncome'].isna() & df_train['NumberOfDependents'].isna(),
            df_train['MonthlyIncome'].isna() & df_train['NumberOfDependents'].notna(),
            df_train['MonthlyIncome'].notna() & df_train['NumberOfDependents'].isna(),
        ],
        ['收入+家属 双缺失', '仅收入缺失', '仅家属缺失'],
        default='无缺失'
    ), index=df_train.index)

    # 固定类别顺序，确保四类始终出现在表中（样本数为 0 的类别也保留）
    PATTERN_ORDER = ['无缺失', '仅收入缺失', '仅家属缺失', '收入+家属 双缺失']
    pat_tab = pattern.value_counts().reindex(PATTERN_ORDER, fill_value=0).to_frame('样本数')
    pat_tab['占比%'] = (pat_tab['样本数'] / len(df_train) * 100).round(3)
    pat_tab['违约率%'] = pattern.groupby(pattern).apply(
        lambda idx: df_train.loc[idx.index, TARGET].mean() * 100
    ).reindex(PATTERN_ORDER).round(3)
    # 样本数为 0 的类别，违约率无定义 → 用 "—" 占位，避免显示 NaN
    pat_tab.loc[pat_tab['样本数'] == 0, '违约率%'] = np.nan
    print(pat_tab.to_string(na_rep='—'))

    # 结构性缺失提示：某一模式样本数为 0 往往意味着变量间存在蕴含关系
    n_only_dep = int(pat_tab.loc['仅家属缺失', '样本数'])
    if n_only_dep == 0:
        print("\n  ⚠ 注意：「仅家属缺失」模式样本数为 0，")
        print("     说明 NumberOfDependents 缺失时 MonthlyIncome 必然也缺失，")
        print("     即 NumberOfDependents.isna() ⟹ MonthlyIncome.isna() 是结构性缺失关系。")
        print("     这意味着两个缺失指示变量并非相互独立，")
        print("     第三部分做 VIF 检验时需特别关注 Dependents_isna_flag 与 Income_isna_flag 的共线性。")
    else:
        print(f"\n  「仅家属缺失」共 {n_only_dep:,} 条（{n_only_dep / len(df_train) * 100:.3f}%），")
        print("  说明家属缺失并非收入缺失的子集，两个缺失指示变量相对独立。")
    print("""
      ── 解读 ──
        两个缺失变量之间的联合缺失占比较低，说明缺失并非强烈同源；
        若某类缺失模式的违约率显著偏离整体基准，则缺失本身携带信息，
        此时"缺失指示变量"应当作为特征纳入模型（本文件的清洗阶段已生成 *_isna_flag）。
    """)

    _hr("缺失机制检验：缺失是否与违约相关（MAR vs MCAR）")
    rows = []
    for c in MISSING_COLS:
        na_mask = df_train[c].isna()
        rate_na = df_train.loc[na_mask, TARGET].mean()
        rate_ok = df_train.loc[~na_mask, TARGET].mean()
        ct = pd.crosstab(na_mask, df_train[TARGET])
        if ct.shape == (2, 2):
            chi2, p, _, _ = stats.chi2_contingency(ct)
        else:
            chi2, p = np.nan, np.nan
        rows.append({
            '变量': c,
            '缺失组违约率%': round(rate_na * 100, 3),
            '完整组违约率%': round(rate_ok * 100, 3),
            '差异(pp)': round((rate_na - rate_ok) * 100, 3),
            '卡方统计量': round(chi2, 3) if chi2 == chi2 else np.nan,
            'p值': p,
             '缺失与目标是否相关': '是' if (p == p and p < ALPHA) else '否',
        })
    mar_df = pd.DataFrame(rows)
    print(mar_df.to_string(index=False))
    print(f"""
  ── 结论 ──
    · 若 p < {ALPHA} → 拒绝 MCAR，缺失与违约相关（属于 MAR/NMAR），
      缺失不可简单删除，必须保留缺失指示变量并谨慎选择插补方式；
    · 若 p ≥ {ALPHA} → 无证据表明缺失与违约相关，可近似按 MCAR 处理。

  ── 缺失处理方案（第三、四部分共用） ──
    MonthlyIncome（缺失 ≈ 20%）：
      · 若直接删除将损失约 1/5 样本，且可能引入选择偏误，故不删除；
      · 评分卡/OLS：中位数填充 + 缺失指示变量（本文件已生成 MonthlyIncome_fill / Income_isna_flag）；
      · XGBoost：保留原始 NaN，由树模型自行学习缺失的最优分裂方向（效果通常优于填充）。
    NumberOfDependents（缺失 ≈ 2.6%）：
      · 业务上"缺失"多对应"无受抚养人"，用 0（≈中位数）填充 + 指示变量；
      · 测试集必须使用训练集估计的中位数，避免信息泄露。
""")
    _save_table(miss_df.reset_index().rename(columns={'index': '变量'}), 'table_missing_summary.csv')

    # ── 可视化 ──
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    ax = axes[0]
    c_list = list(miss_train[miss_train > 0].index)
    vals = [miss_train[c] for c in c_list]
    bars = ax.barh([VAR_CN.get(c, c) for c in c_list], vals, color='coral', alpha=0.85, edgecolor='black')
    ax.set_xlabel('缺失样本数')
    ax.set_title('缺失样本数', fontsize=12)
    for b, v, c in zip(bars, vals, c_list):
        ax.text(v + total_missing * 0.01, b.get_y() + b.get_height() / 2,
                f'{v:,} ({v / len(df_train) * 100:.2f}%)', va='center', fontsize=9)
    ax.set_xlim(0, max(vals) * 1.35)
    ax.grid(True, alpha=0.3, axis='x')

    ax = axes[1]
    order = ['无缺失', '仅收入缺失', '仅家属缺失', '收入+家属 双缺失']
    order = [o for o in order if o in pat_tab.index]
    x = np.arange(len(order))
    counts = [pat_tab.loc[o, '样本数'] for o in order]
    rates = [pat_tab.loc[o, '违约率%'] for o in order]
    ax.bar(x - 0.2, counts, 0.4, label='样本数', color='steelblue', alpha=0.85)
    ax.set_ylabel('样本数', color='steelblue')
    ax.set_xticks(x)
    ax.set_xticklabels(order, fontsize=9)
    ax2 = ax.twinx()
    ax2.plot(x + 0.2, rates, 'o-', color='coral', linewidth=2, markersize=7, label='违约率%')
    ax2.axhline(df_train[TARGET].mean() * 100, color='gray', linestyle='--', linewidth=1.5,
                label=f'基准 {df_train[TARGET].mean() * 100:.2f}%')
    ax2.set_ylabel('违约率 (%)', color='coral')
    for xi, r in zip(x, rates):
        ax2.text(xi + 0.2, r + 0.06, f'{r:.2f}%', ha='center', fontsize=8, color='coral')
    ax.set_title('缺失模式与违约率', fontsize=12)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc='center right')

    ax = axes[2]
    for c, color in zip(MISSING_COLS, ['steelblue', 'coral']):
        na_mask = df_train[c].isna()
        if c == 'MonthlyIncome':
            bins = np.linspace(0, df_train[c].quantile(0.99), 40)
            ax.hist(df_train.loc[~na_mask, c].clip(upper=bins[-1]), bins=bins, alpha=0.55,
                    color=color, label=f'{VAR_CN[c]}（完整）', density=True)
            ax.axvline(df_train.loc[~na_mask, c].median(), color=color, linestyle='--', linewidth=2)
    ax.set_title('月收入分布（完整样本）', fontsize=12)
    ax.set_xlabel('月收入')
    ax.set_ylabel('密度')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('缺失值诊断', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    _finish_figure(fig, 'fig02_missing_analysis.png')

    return mar_df


# ─────────────────── 选项 3：描述性统计与单变量分布 ───────────────────

def show_descriptive(df_train):
    """选项3：描述性统计、偏度峰度与单变量分布可视化"""
    X = df_train[FEATURE_COLS]

    _hr("描述性统计（原始数据）")
    desc = X.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    desc['偏度'] = X.skew()
    desc['峰度'] = X.kurt()
    desc = desc.round(4)
    print(desc.to_string())

    _hr("分布形态判定（决定是否需要变换/分箱）")
    rows = []
    for c in FEATURE_COLS:
        st = _summary_stats(df_train[c])
        if abs(st['skew']) < 0.5:
            shape = '近似对称'
        elif abs(st['skew']) < 1:
            shape = '轻度偏态'
        else:
            shape = '严重右偏' if st['skew'] > 0 else '严重左偏'
        rows.append({
            '变量': c,
            '中文名': VAR_CN[c],
            '均值': round(st['mean'], 4),
            '中位数': round(st['median'], 4),
            '标准差': round(st['std'], 4),
            '偏度': round(st['skew'], 3),
            '峰度': round(st['kurt'], 3),
            'IQR异常值占比%': round(st['iqr_outlier_pct'], 3),
            '分布形态': shape,
        })
    shape_df = pd.DataFrame(rows)
    print(shape_df.to_string(index=False))
    print("""
  ── 结论 ──
    · 连续型变量普遍严重右偏、峰度极大（长尾），说明存在极端值；
      OLS 直接使用会产生异方差与杠杆点问题 → 建议对数变换 + 分箱（第三部分）
      或直接由 XGBoost 处理（第四部分，树模型对单调变换不敏感）。
    · 计数型变量大量集中于 0（零膨胀），适合先分箱再计算 WoE。
    · IQR 准则下的"异常值"占比很高，属于长尾分布的正常现象，
      不等于数据错误；真正的数据错误见选项 4（特殊编码、age=0 等）。
""")

    _hr("按违约状态分组的均值对比（单变量区分能力初判）")
    rows = []
    for c in FEATURE_COLS:
        g1 = df_train.loc[df_train[TARGET] == 1, c]
        g0 = df_train.loc[df_train[TARGET] == 0, c]
        pb = _point_biserial(df_train[c], df_train[TARGET])
        d = _cohens_d(df_train[c], df_train[TARGET])
        rows.append({
            '变量': c,
            '违约组均值': round(g1.mean(), 4),
            '正常组均值': round(g0.mean(), 4),
            '点二列相关r': round(pb[0], 4) if pb == pb else np.nan,
            'p值': f"{pb[1]:.3e}" if pb == pb else 'NA',
            "Cohen's d": round(d, 4) if d == d else np.nan,
        })
    grp_df = pd.DataFrame(rows).sort_values("Cohen's d", key=lambda s: s.abs(), ascending=False)
    print(grp_df.to_string(index=False))
    print("""
  注：|Cohen's d| 的经验标准 —— 0.2 小、0.5 中、0.8 大。
      这里的单变量效应量只反映"边际"差异，未控制其他变量，
      多变量条件下的净效应须在第三部分 OLS/评分卡中重新估计。
""")
    _save_table(shape_df, 'table_descriptive_stats.csv')

    # ── 可视化 ──
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    axes = axes.flatten()

    # 第 1 行：连续型变量的 (对数) 分布
    plot_specs = [
        ('RevolvingUtilizationOfUnsecuredLines', True, True),
        ('age', False, False),
        ('DebtRatio', True, True),
        ('MonthlyIncome', True, True),
    ]
    for ax, (c, logx, clip) in zip(axes[:4], plot_specs):
        s = df_train[c].dropna()
        if logx:
            s = np.log1p(s)
            xlabel = f'log(1 + {VAR_CN[c]})'
        else:
            xlabel = VAR_CN[c]
        ax.hist(s, bins=60, color='steelblue', alpha=0.8, edgecolor='none')
        ax.axvline(s.mean(), color='red', linestyle='--', linewidth=1.5,
                   label=f'均值 {s.mean():.2f}')
        ax.axvline(s.median(), color='green', linestyle='--', linewidth=1.5,
                   label=f'中位数 {s.median():.2f}')
        ax.set_title(f'{VAR_CN[c]} 分布', fontsize=11)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('频数')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

    # 第 2 行：计数型变量的分布（分组柱状图）
    for ax, c in zip(axes[4:], ['NumberOfTime30-59DaysPastDueNotWorse',
                                'NumberOfOpenCreditLinesAndLoans',
                                'NumberRealEstateLoansOrLines',
                                'NumberOfDependents']):
        vc = df_train[c].value_counts().sort_index()
        vc = vc[vc.index <= 20]   # 仅展示主体取值区间
        ax.bar(vc.index, vc.values, color='coral', alpha=0.85, edgecolor='black')
        ax.set_yscale('log')
        ax.set_title(f'{VAR_CN[c]} 分布', fontsize=11)
        ax.set_xlabel('取值')
        ax.set_ylabel('频数（对数）')
        ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('单变量分布（上排：连续型；下排：计数型）', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _finish_figure(fig, 'fig03_univariate_distribution.png')

    # ── 按违约状态分组的箱线图 ──
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    axes = axes.flatten()
    for ax, c in zip(axes, FEATURE_COLS):
        g1 = df_train.loc[df_train[TARGET] == 1, c].dropna()
        g0 = df_train.loc[df_train[TARGET] == 0, c].dropna()
        if c in CONTINUOUS_COLS:
            p1, p99 = np.percentile(g0, [1, 99])
            span = p99 - p1 if p99 > p1 else 1
            g1p = g1.clip(p1 - 0.5 * span, p99 + 0.5 * span)
            g0p = g0.clip(p1 - 0.5 * span, p99 + 0.5 * span)
        else:
            g1p, g0p = g1, g0
        bp = ax.boxplot([g0p, g1p], labels=['正常 (0)', '违约 (1)'],
                        patch_artist=True, showfliers=False, widths=0.55)
        for patch, color in zip(bp['boxes'], ['steelblue', 'coral']):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.set_title(f'{VAR_CN[c]}', fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
    plt.suptitle('各变量按违约状态分组的分布对比（已裁去 1%/99% 尾部极值）', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _finish_figure(fig, 'fig04_boxplot_by_target.png')

    return shape_df, grp_df


# ─────────────────── 选项 4：数据质量问题诊断 ───────────────────

def show_data_quality(df_train):
    """
    选项4：数据质量问题诊断
      - 特殊编码 96/98（三个逾期次数变量）
      - 年龄异常（age=0 / age<18 / age>100）
      - 额度使用率越界（>1）
      - 负债率异常（=0 且收入缺失 / 极端大值）
      - 收入为 0、受抚养人数极端值
    最终汇总为一张"质量问题清单"，作为选项 8 清洗规则的依据。
    """
    issues = []
    n = len(df_train)
    bad_base = df_train[TARGET].mean()

    # ── 4.1 特殊编码 96 / 98 ──
    _hr("问题 1：逾期次数变量的特殊编码（96 / 98）")
    rows = []
    for c in LATE_COLS:
        vc = df_train[c].value_counts().sort_index()
        special = vc[vc.index >= 90]
        n_special = int(special.sum())
        rate = df_train.loc[df_train[c] >= 90, TARGET].mean() if n_special else np.nan
        rows.append({
            '变量': c,
            '特殊取值': dict(special),
            '特殊编码样本数': n_special,
            '占比%': round(n_special / n * 100, 4),
            '该组违约率%': round(rate * 100, 2) if rate == rate else np.nan,
            '正常取值最大': int(df_train.loc[df_train[c] < 90, c].max()),
        })
    special_df = pd.DataFrame(rows)
    print(special_df.to_string(index=False))

    # 三列特殊编码是否为同一批记录
    mask_any = (df_train[LATE_COLS] >= 90).any(axis=1)
    mask_all = (df_train[LATE_COLS] >= 90).all(axis=1)
    print(f"\n  任一逾期变量为特殊编码的记录数: {int(mask_any.sum())}")
    print(f"  三个逾期变量**同时**为特殊编码的记录数: {int(mask_all.sum())}")
    if mask_any.sum():
        print(f"  特殊编码组违约率: {df_train.loc[mask_any, TARGET].mean() * 100:.2f}%  "
              f"（全样本 {bad_base * 100:.2f}%）")
    print("""
  ── 处理建议 ──
    96 与 98 并非真实的"逾期次数"，而是数据提供方的特殊标记
    （业界惯例：96 表示"至少 96 次"级别的极度严重逾期，98 常为未知/未披露）。
    证据：该组违约率远高于全样本基准，说明其确实代表最高风险群体。
    因此不宜当连续数值参与线性建模，推荐：
      · 截断为 96（保留"极度严重"的序数语义），
      · 同时生成 late_special_flag 二值标志位保留"这类记录特殊"的信息。
""")
    issues.append({'问题': '逾期次数含特殊编码 96/98', '涉及变量': '/'.join(LATE_COLS),
                   '数量': int(mask_any.sum()),
                   '占比%': round(mask_any.mean() * 100, 4),
                   '处理方式': '截断为 96 + late_special_flag'})

    # ── 4.2 年龄异常 ──
    _hr("问题 2：年龄异常")
    n_age0 = int((df_train['age'] == 0).sum())
    n_age_lt18 = int((df_train['age'] < 18).sum())
    n_age_gt100 = int((df_train['age'] > 100).sum())
    print(f"  age == 0        : {n_age0} 条  ← 明显的数据错误")
    print(f"  age < 18        : {n_age_lt18} 条")
    print(f"  age > 100       : {n_age_gt100} 条（max = {int(df_train['age'].max())}）")
    print(f"  正常区间 18~100 : {int(((df_train['age'] >= 18) & (df_train['age'] <= 100)).sum())} 条 "
          f"({((df_train['age'] >= 18) & (df_train['age'] <= 100)).mean() * 100:.4f}%)")
    print(f"  年龄中位数: {df_train['age'].median():.0f}")
    print("""
  ── 处理建议 ──
    仅 1 条 age=0 的记录，占比可忽略，但线性模型会把它识别为
    "极端年轻客户"从而严重扭曲年龄系数 → 置为缺失后用训练集中位数填充。
""")
    issues.append({'问题': '年龄异常（<18 或 >100）', '涉及变量': 'age',
                   '数量': n_age_lt18 + n_age_gt100, '占比%': round((n_age_lt18 + n_age_gt100) / n * 100, 4),
                   '处理方式': '置空后按训练集中位数填充'})

    # ── 4.3 额度使用率越界 ──
    _hr("问题 3：额度使用率越界（理论区间 [0, 1]）")
    ru = df_train['RevolvingUtilizationOfUnsecuredLines']
    print(f"  RU == 0         : {int((ru == 0).sum()):,} 条 ({(ru == 0).mean() * 100:.2f}%)  ← 未使用任何循环额度")
    print(f"  RU ∈ (0, 1]     : {int(((ru > 0) & (ru <= 1)).sum()):,} 条 ({((ru > 0) & (ru <= 1)).mean() * 100:.2f}%)")
    print(f"  RU > 1          : {int((ru > 1).sum()):,} 条 ({(ru > 1).mean() * 100:.2f}%)  ← 超出总额度")
    print(f"  RU > 2          : {int((ru > 2).sum()):,} 条")
    print(f"  RU > 10         : {int((ru > 10).sum()):,} 条   最大值 = {ru.max():,.0f}")
    print(f"  越界组违约率: {df_train.loc[ru > 1, TARGET].mean() * 100:.2f}%  "
          f"| 合理区间组违约率: {df_train.loc[ru <= 1, TARGET].mean() * 100:.2f}%")
    print("""
  ── 处理建议 ──
    越界的原因可能是额度为负、超限或数据录入错误；但更重要的是：
    越界组的违约率明显高于合理区间，说明"越界"本身是强风险信号。
    若直接截断到 1 会丢失这一信息 → 推荐"截断 + 标志位"双轨处理：
      RevolvingUtilization ← clip(0, 1)，另加 RU_over_limit_flag。
""")
    issues.append({'问题': '额度使用率 > 1（越界）', '涉及变量': 'RevolvingUtilizationOfUnsecuredLines',
                   '数量': int((ru > 1).sum()), '占比%': round((ru > 1).mean() * 100, 4),
                   '处理方式': '截断到 1 + RU_over_limit_flag'})

    # ── 4.4 负债率异常 ──
    _hr("问题 4：负债率 DebtRatio 异常")
    dr = df_train['DebtRatio']
    inc_na = df_train['MonthlyIncome'].isna()
    print(f"  DebtRatio == 0            : {int((dr == 0).sum()):,} 条 ({(dr == 0).mean() * 100:.2f}%)")
    print(f"  DebtRatio > 1             : {int((dr > 1).sum()):,} 条 ({(dr > 1).mean() * 100:.2f}%)")
    print(f"  DebtRatio > 10            : {int((dr > 10).sum()):,} 条")
    print(f"  DebtRatio 中位数/最大值   : {dr.median():.4f} / {dr.max():,.0f}")
    print(f"  99.5 分位                 : {dr.quantile(0.995):,.2f}")
    ct = pd.crosstab(dr == 0, inc_na)
    print(f"\n  【DebtRatio==0 与 收入缺失 的交叉表】")
    ct.index = ['DebtRatio != 0', 'DebtRatio == 0']
    ct.columns = ['收入完整', '收入缺失']
    print(ct.to_string())
    zero_and_na = int(((dr == 0) & inc_na).sum())
    print(f"""
  ── 处理建议 ──
    DebtRatio = 月债务支出 ÷ 月总收入，分母缺失时该值便失去意义。
    交叉表显示 DebtRatio==0 的 {int((dr == 0).sum())} 条中有 {zero_and_na} 条同时收入缺失，
    这类记录的 DebtRatio 属于"计算不可靠"而非"无负债"，需单独打标
    （DebtRatio_unreliable_flag），并对右尾（>99.5 分位 ≈ {dr.quantile(0.995):,.1f}）截断，
    避免 OLS 被少数极端杠杆点主导。
""")
    issues.append({'问题': 'DebtRatio==0 且收入缺失（不可靠）', '涉及变量': 'DebtRatio',
                   '数量': zero_and_na, '占比%': round(zero_and_na / n * 100, 4),
                   '处理方式': 'DebtRatio_unreliable_flag'})
    issues.append({'问题': 'DebtRatio 极端大值（右尾）', '涉及变量': 'DebtRatio',
                   '数量': int((dr > dr.quantile(0.995)).sum()),
                   '占比%': round((dr > dr.quantile(0.995)).mean() * 100, 4),
                   '处理方式': f'按 99.5 分位（{dr.quantile(0.995):,.1f}）截断'})

    # ── 4.5 收入与其他计数变量 ──
    _hr("问题 5：收入为 0 及其他计数变量极端值")
    inc = df_train['MonthlyIncome']
    print(f"  MonthlyIncome == 0 : {int((inc == 0).sum()):,} 条 ({(inc == 0).mean() * 100:.2f}%)")
    print(f"  收入为 0 组违约率  : {df_train.loc[inc == 0, TARGET].mean() * 100:.2f}%  "
          f"| 收入>0 组: {df_train.loc[inc > 0, TARGET].mean() * 100:.2f}%")
    print(f"  收入中位数/最大值  : {inc.median():,.0f} / {inc.max():,.0f}")
    print(f"  NumberOfDependents 最大值: {df_train['NumberOfDependents'].max():.0f} "
          f"（>10 的样本 {int((df_train['NumberOfDependents'] > 10).sum())} 条）")
    print(f"  NumberOfOpenCreditLinesAndLoans 最大值: {df_train['NumberOfOpenCreditLinesAndLoans'].max()}")
    print(f"  NumberRealEstateLoansOrLines 最大值: {df_train['NumberRealEstateLoansOrLines'].max()}")
    print("""
  ── 处理建议 ──
    收入为 0：无法区分"真实无收入"（失业/学生）与"未披露"，且该组违约率明显偏高，
      建议置为缺失后按中位数填充，并保留 Income_is_zero_flag。
    受抚养人数：>10 属于不合理值，按业务上限 10 截断。
    信贷账户数 / 房产贷款数：极值（58 / 54）可能是"合并账户"统计口径，
      占比极低且方向合理，保留原值由分箱与树模型处理。
""")
    issues.append({'问题': '月收入为 0（疑似未披露）', '涉及变量': 'MonthlyIncome',
                   '数量': int((inc == 0).sum()), '占比%': round((inc == 0).mean() * 100, 4),
                   '处理方式': '置空后中位数填充 + Income_is_zero_flag'})
    issues.append({'问题': '受抚养人数 > 10', '涉及变量': 'NumberOfDependents',
                   '数量': int((df_train['NumberOfDependents'] > 10).sum()),
                   '占比%': round((df_train['NumberOfDependents'] > 10).mean() * 100, 4),
                   '处理方式': '截断到 10'})

    # ── 汇总清单 ──
    _hr("数据质量问题清单（清洗规则依据）")
    issues_df = pd.DataFrame(issues)
    print(issues_df.to_string(index=False))
    print(f"""
  ── 重要原则 ──
    以上所有阈值（中位数、分位数、截断上限）都必须**只在训练集上估计**，
    再原样应用到测试集与新样本，否则会造成信息泄露、使线下评估虚高。
    选项 8 的 fit_cleaning_params() / apply_cleaning() 正是按此原则实现。
""")
    _save_table(issues_df, 'table_quality_issues.csv')

    # ── 可视化 ──
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    ax = axes[0, 0]
    x = np.arange(len(LATE_COLS))
    w = 0.25
    for i, c in enumerate(LATE_COLS):
        vc = df_train[c].value_counts()
        normal = int(vc[(vc.index >= 0) & (vc.index < 90)].sum())
        s96 = int(vc.get(96, 0))
        s98 = int(vc.get(98, 0))
        ax.bar(i - w, normal, w, label='正常取值 (<90)' if i == 0 else None, color='steelblue', alpha=0.85)
        ax.bar(i, s96, w, label='特殊编码 96' if i == 0 else None, color='coral', alpha=0.9)
        ax.bar(i + w, s98, w, label='特殊编码 98' if i == 0 else None, color='darkred', alpha=0.9)
        ax.text(i, normal * 1.3, f'{normal:,}', ha='center', fontsize=8)
        ax.text(i, s96 * 1.5, f'{s96}', ha='center', fontsize=8, color='coral')
    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels([VAR_CN[c] for c in LATE_COLS], fontsize=9)
    ax.set_ylabel('频数（对数）')
    ax.set_title('逾期次数变量的特殊编码', fontsize=12)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    ax = axes[0, 1]
    s = df_train.loc[df_train['RevolvingUtilizationOfUnsecuredLines'] > 0,
                     'RevolvingUtilizationOfUnsecuredLines']
    ax.hist(np.log10(s), bins=60, color='steelblue', alpha=0.8, edgecolor='none')
    ax.axvline(0, color='red', linestyle='--', linewidth=2, label='RU = 1（理论上限）')
    ax.set_yscale('log')
    ax.set_xlabel('log10(额度使用率)')
    ax.set_ylabel('频数（对数）')
    ax.set_title(f'额度使用率分布（>1 越界 {int((df_train["RevolvingUtilizationOfUnsecuredLines"] > 1).sum()):,} 条）',
                 fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    ax = axes[1, 0]
    dr_pos = df_train.loc[df_train['DebtRatio'] > 0, 'DebtRatio']
    ax.hist(np.log10(dr_pos), bins=70, color='coral', alpha=0.85, edgecolor='none')
    ax.axvline(np.log10(df_train['DebtRatio'].quantile(0.995)) if df_train['DebtRatio'].quantile(0.995) > 0 else 0,
               color='red', linestyle='--', linewidth=2,
               label=f"99.5% 分位 {df_train['DebtRatio'].quantile(0.995):,.0f}")
    ax.set_yscale('log')
    ax.set_xlabel('log10(负债率)')
    ax.set_ylabel('频数（对数）')
    ax.set_title('负债率分布（严重右偏）', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    ax = axes[1, 1]
    mask_any = (df_train[LATE_COLS] >= 90).any(axis=1)
    groups = {
        '正常样本': ~mask_any,
        '特殊编码': mask_any,
        '年龄异常': df_train['age'] < 18,
        '额度越界': df_train['RevolvingUtilizationOfUnsecuredLines'] > 1,
        '收入为0': df_train['MonthlyIncome'] == 0,
    }
    names, rates, counts = [], [], []
    for k, m in groups.items():
        m = pd.Series(m, index=df_train.index).fillna(False)
        if m.sum() == 0:
            continue
        names.append(k)
        rates.append(df_train.loc[m, TARGET].mean() * 100)
        counts.append(int(m.sum()))
    cols = ['coral' if r > bad_base * 100 else 'steelblue' for r in rates]
    bars = ax.bar(names, rates, color=cols, alpha=0.85, edgecolor='black')
    ax.axhline(bad_base * 100, color='black', linestyle='--', linewidth=1.5,
               label=f'全样本基准 {bad_base * 100:.2f}%')
    for b, r, c in zip(bars, rates, counts):
        ax.text(b.get_x() + b.get_width() / 2, r + 0.4, f'{r:.2f}%\n(n={c:,})',
                ha='center', fontsize=8)
    ax.set_ylabel('违约率 (%)')
    ax.set_title('各异常群体的违约率对比（验证异常是否携带风险信息）', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, max(rates) * 1.35)

    plt.suptitle('数据质量问题诊断', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    _finish_figure(fig, 'fig05_data_quality.png')

    return issues_df


# ─────────────────── 选项 5：相关性分析与多重共线性 ───────────────────

def show_correlation(df_train):
    """选项5：Pearson / Spearman 相关矩阵，识别共线变量对（为 OLS 与评分卡规避共线性）"""
    # 使用原始取值计算相关：相关系数是"取值层面"的统计量，
    # 截断会把真实关系人为压缩；极端值的影响则通过 Pearson vs Spearman 的分歧来诊断。
    X = df_train[FEATURE_COLS]

    pearson = X.corr(method='pearson')
    spearman = X.corr(method='spearman')

    _hr("高相关变量对（|Pearson r| ≥ 0.5 或 |Spearman ρ| ≥ 0.5）")
    pairs = []
    cols = list(pearson.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = pearson.iloc[i, j]
            rs = spearman.iloc[i, j]
            if abs(r) >= 0.5 or abs(rs) >= 0.5:
                if abs(r) - abs(rs) >= 0.3:
                    note = 'Pearson≫Spearman：关联主要由极端值驱动'
                elif cols[i] in LATE_COLS and cols[j] in LATE_COLS:
                    note = '同期逾期行为同源'
                else:
                    note = '需关注'
                pairs.append({
                    '变量 A': cols[i], '变量 B': cols[j],
                    'Pearson r': round(r, 4), 'Spearman ρ': round(rs, 4),
                    '关联解释': note,
                })
    if pairs:
        pairs_df = pd.DataFrame(pairs).sort_values('Pearson r', key=lambda s: s.abs(), ascending=False)
        print(pairs_df.to_string(index=False))
    else:
        pairs_df = pd.DataFrame(columns=['变量 A', '变量 B', 'Pearson r', 'Spearman ρ', '关联解释'])
        print("  未发现 |r| ≥ 0.5 的变量对")

    # ── 极端值影响诊断：Pearson 与 Spearman 分歧 ──
    _hr("Pearson 与 Spearman 分歧诊断（极端值的影响）")
    normal_mask = ~(df_train[LATE_COLS] >= 90).any(axis=1)   # 剔除 96/98 特殊编码记录
    rows = []
    for i in range(len(LATE_COLS)):
        for j in range(i + 1, len(LATE_COLS)):
            a, b = LATE_COLS[i], LATE_COLS[j]
            rows.append({
                '变量对': f'{VAR_CN[a]} ↔ {VAR_CN[b]}',
                'Pearson(全样本)': round(df_train[a].corr(df_train[b]), 4),
                'Spearman(全样本)': round(df_train[a].corr(df_train[b], method='spearman'), 4),
                'Pearson(剔除特殊码)': round(df_train.loc[normal_mask, a].corr(df_train.loc[normal_mask, b]), 4),
                'Spearman(剔除特殊码)': round(
                    df_train.loc[normal_mask, a].corr(df_train.loc[normal_mask, b], method='spearman'), 4),
            })
    div_df = pd.DataFrame(rows)
    print(div_df.to_string(index=False))
    print(f"""
  ── 这是一个重要发现 ──
    三个"逾期次数"变量的 Pearson 相关高达 0.98 以上，但 Spearman 秩相关仅 0.25~0.32。
    差异来源：全表仅 {int((df_train[LATE_COLS] >= 90).any(axis=1).sum())} 条记录（0.18%）携带 96/98 特殊编码，
    这些点的取值远大于其他样本（其他样本最大仅 17 次），
    在 Pearson 公式中贡献了绝大部分的离差平方和，把相关系数"拉"到接近 1。
    剔除这 {int((df_train[LATE_COLS] >= 90).any(axis=1).sum())} 条后，Pearson 与 Spearman 基本一致（约 0.24~0.30）。

  ── 对建模的直接含义 ──
    ① 对相关性/共线性的判断必须以 **Spearman 秩相关**为主要依据
       （Pearson 在本数据集上被极端值严重误导）；
       结论修正：三个逾期变量之间的真实关联只有中等强度，
       OLS 的多重共线性风险**远小于** Pearson 矩阵所暗示的程度，
       但 96/98 这 269 条记录会成为 OLS 中的高杠杆点，正是必须做截断处理的原因。
    ② 这 269 条记录的违约率高达 54.65%（全样本 6.68%），
       是"极端值同时也是强信号"的典型情形，不能简单删除，
       应通过"截断 + late_special_flag"保留信息（见选项 4 与选项 8）。
""")

    _hr("与目标变量的相关性 / 单变量判别力排序")
    rows = []
    for c in FEATURE_COLS:
        rp, pp = _point_biserial(X[c], df_train[TARGET])
        d = pd.DataFrame({'x': X[c], 'y': df_train[TARGET]}).dropna()
        rs, ps = stats.spearmanr(d['x'], d['y']) if len(d) > 10 else (np.nan, np.nan)
        rows.append({
            '变量': c,
            '中文名': VAR_CN[c],
            'Pearson r': round(rp, 4),
            'Spearman ρ': round(rs, 4),
            "Cohen's d": round(_cohens_d(X[c], df_train[TARGET]), 4),
            'p值(Pearson)': f'{pp:.2e}',
        })
    corr_target = pd.DataFrame(rows).sort_values('Spearman ρ', key=lambda s: s.abs(), ascending=False)

    print(corr_target.to_string(index=False))

    ru_pear = float(corr_target.loc[corr_target['变量'] ==
                                    'RevolvingUtilizationOfUnsecuredLines', 'Pearson r'].iloc[0])
    ru_spear = float(corr_target.loc[corr_target['变量'] ==
                                     'RevolvingUtilizationOfUnsecuredLines', 'Spearman ρ'].iloc[0])
    print(f"""
  ── 另一处 Pearson 失效的例子：额度使用率 ──
    与标签的 Pearson r = {ru_pear:.4f}（几乎为 0），Spearman ρ = {ru_spear:.4f}（明显不为 0）。
    原因是该变量存在极少数极大值（最大 50,708），把 Pearson 的分母（标准差）撑大；
    而实际上它的违约率随取值单调上升（见选项 6 的分箱违约率：从 1.4% 升到 23.2%）。
    ⇒ 本数据集上判断"变量与标签是否有关系"应以 **Spearman + 分箱违约率** 为准，
      Pearson 只适合在极端值处理之后使用。
""")

    _hr("多重共线性研判（对第三部分 OLS / 评分卡的影响）")
    print("""
  · 三个"逾期次数"变量（30-59天 / 60-89天 / 90天以上）刻画的是同一潜在构念
    "历史逾期严重程度"的不同切面，因此存在真实的相关结构；
    但按上面的分歧诊断，其**秩层面**的真实关联只有中等强度（ρ ≈ 0.25~0.30），
    远小于 Pearson 矩阵（r ≈ 0.98）给人的印象。
  · 对 OLS：共线性风险中等而非严重，但仍建议：
      ① 计算并报告 VIF（阈值 5，严格可用 10）；
      ② 若 VIF 超阈值，合并为单一序数变量（如"最严重逾期等级"或加权逾期次数）；
      ③ 无论是否合并，都必须先做 96/98 截断处理，
         否则 269 条极端记录会同时制造高杠杆点与伪共线性。
  · 对逻辑回归评分卡：WoE 分箱把非线性与共线影响吸收到单变量层面，
    但仍建议做变量聚类（每簇只保留 IV 最高的一个），
    例如三个逾期变量中保留 IV 最高的"逾期90天以上次数"。
  · 对 XGBoost：树模型对共线性不敏感，可全部保留，
    但 SHAP 的归因会在共线变量之间"分摊"同一份贡献，
    解读单个特征重要性时须把这一簇变量放在一起看（第五部分会详细讨论）。
""")
    _save_table(pairs_df, 'table_high_corr_pairs.csv')
    _save_table(div_df, 'table_pearson_spearman_divergence.csv')
    _save_table(corr_target, 'table_corr_with_target.csv')

    # ── 可视化 ──
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    def _heat(ax, mat, title):
        im = ax.imshow(mat.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        ax.set_xticks(range(len(mat.columns)))
        ax.set_xticklabels([VAR_CN.get(c, c) for c in mat.columns], rotation=90, fontsize=8)
        ax.set_yticks(range(len(mat.index)))
        ax.set_yticklabels([VAR_CN.get(c, c) for c in mat.index], fontsize=8)
        for i in range(len(mat.index)):
            for j in range(len(mat.columns)):
                v = mat.values[i, j]
                if i != j and abs(v) >= 0.3:
                    ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=6,
                            color='white' if abs(v) > 0.6 else 'black')
        ax.set_title(title, fontsize=12)
        plt.colorbar(im, ax=ax, shrink=0.85)

    _heat(axes[0], pearson, 'Pearson 相关矩阵')
    _heat(axes[1], spearman, 'Spearman 秩相关矩阵')

    ax = axes[2]
    ct = corr_target.sort_values('Spearman ρ')
    colors = ['coral' if v > 0 else 'steelblue' for v in ct['Spearman ρ']]
    bars = ax.barh([VAR_CN[c] for c in ct['变量']], ct['Spearman ρ'], color=colors, alpha=0.85,
                   edgecolor='black')
    ax.axvline(0, color='black', linewidth=1)
    for b, v in zip(bars, ct['Spearman ρ']):
        ax.text(v + (0.005 if v > 0 else -0.005), b.get_y() + b.get_height() / 2,
                f'{v:.3f}', va='center', ha='left' if v > 0 else 'right', fontsize=8)
    ax.set_xlabel('与标签的 Spearman 秩相关 ρ')
    ax.set_title('单变量判别力排序', fontsize=12)
    ax.grid(True, alpha=0.3, axis='x')
    ax.set_xlim(min(ct['Spearman ρ']) * 1.4, max(ct['Spearman ρ']) * 1.6)

    plt.suptitle('相关性分析（基于原始取值）', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    _finish_figure(fig, 'fig06_correlation.png')

    return pairs_df, corr_target


# ─────────────────── 选项 6：变量-目标初步关系（分箱违约率 + IV 粗筛） ───────────────────

def show_binning_iv(df_train, n_bins=10):
    """
    选项6：等频分箱违约率 + IV 粗筛

    与第三部分的分工：
      本选项使用**等频 10 箱**快速判断变量是否有信号、趋势是否单调 —— 属于"粗筛"；
      第三部分在此基础上用卡方/决策树**最优分箱**，得到正式 WoE 与 IV 进入评分卡。

    注意：IV 粗筛在**原始取值**上计算，不先做截断清洗。
      原因：分箱是按取值划分的变换，对极端值天然稳健——极端值会自然落入首/末箱，
      若先截断（如把额度使用率截到 1、把 96/98 截到 96）反而会把"越界""极度严重逾期"
      这些强风险信息抹平，低估变量 IV。是否合并这些极端箱，留给第三部分的最优分箱决策。
    """
    y = df_train[TARGET]

    _hr(f"等频 {n_bins} 箱违约率与 IV 粗筛（原始取值，全样本）")
    rows = []
    detail_tables = {}
    for c in FEATURE_COLS:
        tab = pd.DataFrame({'x': df_train[c], 'y': y}).dropna()
        btab, iv, rho = _woe_iv_table(tab['x'], tab['y'], n_bins=n_bins)
        if btab is None:
            continue
        detail_tables[c] = btab
        # 单调性：箱数 < 3 时该检验无意义（两箱必然单调）
        if rho != rho:
            mono = '仅两箱（单调性不适用）'
        elif abs(rho) >= 0.8:
            mono = '单调'
        elif abs(rho) >= 0.5:
            mono = '弱单调'
        else:
            mono = '非单调'
        rows.append({
            '变量': c,
            '中文名': VAR_CN[c],
            'IV': round(iv, 4),
            'IV强度': _iv_strength(iv),
            '箱数': len(btab),
            '首箱违约率%': round(btab['违约率'].iloc[0] * 100, 3),
            '末箱违约率%': round(btab['违约率'].iloc[-1] * 100, 3),
            '最大箱违约率%': round(btab['违约率'].max() * 100, 3),
            '单调性(Spearman)': round(rho, 3) if rho == rho else np.nan,
            '趋势形态': mono,
        })
    iv_df = pd.DataFrame(rows).sort_values('IV', ascending=False).reset_index(drop=True)
    iv_df.insert(0, 'IV排名', np.arange(1, len(iv_df) + 1))
    print(iv_df.to_string(index=False))
    print("""
  ── IV 强度经验标准 ──
    IV < 0.02  无预测力（建议剔除）
    0.02~0.1   弱预测力
    0.1~0.3    中等预测力（评分卡主力变量区间）
    0.3~0.5    强预测力
    IV > 0.5   极强预测力

  ── 关于 IV > 0.5 的特别说明（避免误判为过拟合）──
    "分箱过细导致的 IV 虚高"需同时满足两个条件：① 箱数很多（≥6 箱）；
    ② 每箱样本占比很小。请对照上表的「箱数」列判断：
    若某变量 IV 很高但只有 2~3 箱，说明它的判别力来自
    "有/无逾期"这类本质性的单一分界，属于真实强信号，不必剔除；
    反之若某变量 IV 很高且箱数多、各箱占比小，则需在第三部分合并相邻箱后重算 IV 验证。
""")

    top_vars = iv_df['变量'].head(6).tolist()

    # ── 逐变量明细（展示前 3 个最强变量） ──
    for c in top_vars[:3]:
        _hr(f"分箱明细：{VAR_CN[c]}（{c}）")
        show_tab = detail_tables[c][['分箱', '样本数', '违约数', '违约率', '好客户占比', '坏客户占比', 'WoE', 'IV贡献', '累计IV']]
        show_tab = show_tab.copy()
        show_tab['违约率'] = (show_tab['违约率'] * 100).round(3).astype(str) + '%'
        show_tab['好客户占比'] = (show_tab['好客户占比'] * 100).round(2).astype(str) + '%'
        show_tab['坏客户占比'] = (show_tab['坏客户占比'] * 100).round(2).astype(str) + '%'
        show_tab['WoE'] = show_tab['WoE'].round(4)
        show_tab['IV贡献'] = show_tab['IV贡献'].round(4)
        show_tab['累计IV'] = show_tab['累计IV'].round(4)
        print(show_tab.to_string(index=False))

    _hr("分箱违约率趋势解读与对第三部分的建议")
    print(f"""
  · 强信号变量（IV 排名前 3）：{', '.join(VAR_CN[v] for v in iv_df['变量'].head(3))}
  · 单调性良好的变量最适合直接转为评分卡变量；
    非单调的变量在最优分箱阶段需要通过"分组合并"把趋势理顺，
    否则 WoE 与违约率的关系会出现正负反复，评分卡解释性变差。
  · 分箱注意事项：
      ① 每箱样本占比不宜低于 5%（否则 WoE 估计不稳定，容易在样本外翻转）；
      ② 若某箱违约率为 0，WoE 无定义，需与相邻箱合并或做平滑；
      ③ 分箱必须在训练集上完成并固化切点，测试集按同一套切点映射（第四部分 PSI 的前提）。
  · 下一步（第三部分）：
      对 IV ≥ 0.02 的变量做最优分箱 → 计算正式 WoE/IV → 检验 VIF →
      建立 OLS 基线（解释效应的方向与显著性）→ 逻辑回归评分卡（PD 校准 + 分数刻度）。
""")
    _save_table(iv_df, 'table_iv_rough.csv')
    for c in top_vars[:3]:
        _save_table(detail_tables[c], f'table_iv_detail_{c}.csv')

    # ── 可视化 1：IV 排序 + 分箱违约率热力图 ──
    fig, axes = plt.subplots(1, 2, figsize=(19, 7), gridspec_kw={'width_ratios': [1, 1.5]})

    ax = axes[0]
    colors = []
    for iv in iv_df['IV']:
        if iv < 0.02:
            colors.append('gray')
        elif iv < 0.1:
            colors.append('steelblue')
        elif iv < 0.3:
            colors.append('orange')
        else:
            colors.append('coral')
    bars = ax.barh([VAR_CN[c] for c in iv_df['变量']], iv_df['IV'], color=colors, alpha=0.85,
                   edgecolor='black')
    for b, v in zip(bars, iv_df['IV']):
        ax.text(v + max(iv_df['IV']) * 0.015, b.get_y() + b.get_height() / 2, f'{v:.4f}',
                va='center', fontsize=8)
    for thr, lab in [(0.02, '弱 0.02'), (0.1, '中 0.1'), (0.3, '强 0.3')]:
        ax.axvline(thr, color='black', linestyle=':', linewidth=1.2)
        ax.text(thr, len(iv_df) - 0.3, lab, fontsize=8, rotation=90, va='top')
    ax.invert_yaxis()
    ax.set_xlabel('IV（等频 10 箱粗筛值）')
    ax.set_title('变量 IV 排序（信息量粗筛）', fontsize=12)
    ax.grid(True, alpha=0.3, axis='x')
    ax.set_xlim(0, max(iv_df['IV']) * 1.25)

    ax = axes[1]
    order = iv_df['变量'].tolist()
    mat = np.full((len(order), n_bins), np.nan)
    for i, c in enumerate(order):
        rates = detail_tables[c]['违约率'].values
        mat[i, :len(rates)] = rates * 100
    # 箱数不足 n_bins 的变量留白（用浅灰底色表示"该变量无此箱"）
    cmap_bad = plt.get_cmap('YlOrRd').copy()
    cmap_bad.set_bad('#e8e8e8')
    mat_masked = np.ma.masked_invalid(mat)
    im = ax.imshow(mat_masked, cmap=cmap_bad, aspect='auto')
    ax.set_xticks(range(n_bins))
    ax.set_xticklabels([f'D{i + 1}' for i in range(n_bins)], fontsize=9)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([VAR_CN[c] for c in order], fontsize=9)
    for i in range(len(order)):
        for j in range(n_bins):
            v = mat[i, j]
            if v == v:
                ax.text(j, i, f'{v:.1f}', ha='center', va='center', fontsize=7,
                        color='white' if v > np.nanmax(mat) * 0.6 else 'black')
    ax.set_xlabel('等频分箱（D1 = 取值最小，D10 = 取值最大；灰色 = 该变量箱数不足）')
    ax.set_title('各变量分箱违约率热力图（%）', fontsize=12)
    plt.colorbar(im, ax=ax, label='违约率 (%)')

    plt.suptitle('变量-目标初步关系：IV 粗筛与分箱违约率', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    _finish_figure(fig, 'fig07_iv_and_badrate.png')

    # ── 可视化 2：Top6 变量的分箱违约率曲线（含箱内样本占比） ──
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    axes = axes.flatten()
    for ax, c in zip(axes, top_vars):
        t = detail_tables[c]
        xs = np.arange(len(t))
        ax.plot(xs, t['违约率'] * 100, 'o-', color='coral', linewidth=2.2, markersize=8,
                label='分箱违约率')
        ax.axhline(y.mean() * 100, color='black', linestyle='--', linewidth=1.5,
                   label=f"基准 {y.mean() * 100:.2f}%")
        ax.set_xticks(xs)
        ax.set_xticklabels([str(i)[:22] for i in t['分箱']], rotation=45, ha='right', fontsize=7)
        iv_val = float(iv_df.loc[iv_df['变量'] == c, 'IV'].iloc[0])
        rho_val = float(iv_df.loc[iv_df['变量'] == c, '单调性(Spearman)'].iloc[0])
        ax.set_title(f'{VAR_CN[c]}\nIV = {iv_val:.4f} ｜ 单调性 ρ = {rho_val:.2f}', fontsize=11)
        ax.set_xlabel('分箱')
        ax.set_ylabel('违约率 (%)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')
        ax2 = ax.twinx()
        ax2.bar(xs, t['样本占比'] * 100, alpha=0.18, color='steelblue', width=0.6)
        ax2.set_ylabel('样本占比 (%)', color='steelblue', fontsize=8)
        ax2.set_ylim(0, max(t['样本占比'] * 100) * 4)

    plt.suptitle('IV 最强 6 个变量的分箱违约率曲线（柱形 = 各箱样本占比）', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    _finish_figure(fig, 'fig08_top_iv_badrate_curves.png')

    return iv_df, detail_tables


# ─────────────────── 选项 7：训练集 vs 测试集分布一致性（PSI / KS） ───────────────────

def _build_bins(train_s, n_bins=10, cat_threshold=20):
    """基于训练集建立分箱器：取值种类少按原值分箱，否则按累计频率切分"""
    s = train_s.dropna()
    if s.nunique() <= cat_threshold:
        return 'cat', sorted(pd.unique(s))
    edges = _freq_edges(train_s, n_bins)
    if edges is None:
        return 'cat', sorted(pd.unique(s))
    return 'num', edges


def _apply_bins(series, spec):
    """按训练集分箱器把序列映射为箱标签（缺失单独作为一箱）"""
    mode, param = spec
    na_mask = series.isna()
    if mode == 'cat':
        labels = series.astype('object').where(series.isin(param), other='其他').astype(str)
    else:
        labels = pd.cut(series, bins=param, include_lowest=True, duplicates='drop').astype(str)
    labels = labels.mask(na_mask, 'NaN')
    return labels


def compute_psi(train_s, test_s, n_bins=10, eps=1e-6):
    """
    PSI（Population Stability Index）
        PSI = Σ (实际占比 − 期望占比) × ln(实际占比 / 期望占比)
        期望 = 训练集占比（基线），实际 = 测试集占比
    判定：< 0.1 稳定；0.1~0.25 轻微偏移需关注；> 0.25 显著偏移，模型需重训/重建
    """
    spec = _build_bins(train_s, n_bins)
    tr = _apply_bins(train_s, spec)
    te = _apply_bins(test_s, spec)
    cats = sorted(set(tr.unique()) | set(te.unique()))
    tr_pct = tr.value_counts(normalize=True).reindex(cats, fill_value=0)
    te_pct = te.value_counts(normalize=True).reindex(cats, fill_value=0)
    a = te_pct.clip(lower=eps)
    e = tr_pct.clip(lower=eps)
    psi = float(np.sum((a - e) * np.log(a / e)))
    detail = pd.DataFrame({'箱': cats, '训练集占比': tr_pct.values, '测试集占比': te_pct.values})
    detail['占比差'] = detail['测试集占比'] - detail['训练集占比']
    detail['PSI贡献'] = (a.values - e.values) * np.log(a.values / e.values)
    return psi, detail


def show_train_test_consistency(df_train, df_test):
    """
    选项7：训练集 / 测试集分布一致性检验
      说明：cs-test.csv 无标签，无法评估模型效果；
            但可以检验特征分布是否同源，这决定"训练集上学到的分箱与评分卡能否直接用于测试集"。
      该方法与第四部分模型上线后的 PSI 监控完全一致，此处提前建立流程。
    """
    _hr("训练集 vs 测试集：样本规模与缺失率对比")
    rows = []
    for c in FEATURE_COLS:
        rows.append({
            '变量': c,
            '中文名': VAR_CN[c],
            '训练集均值': round(df_train[c].mean(), 4),
            '测试集均值': round(df_test[c].mean(), 4),
            '均值相对差%': round((df_test[c].mean() - df_train[c].mean()) /
                              (abs(df_train[c].mean()) + 1e-9) * 100, 3),
            '训练集缺失率%': round(df_train[c].isna().mean() * 100, 3),
            '测试集缺失率%': round(df_test[c].isna().mean() * 100, 3),
        })
    scale_df = pd.DataFrame(rows)
    print(scale_df.to_string(index=False))

    _hr("PSI 稳定性检验（以训练集为基期）")
    psi_rows = []
    psi_details = {}
    for c in FEATURE_COLS:
        psi, detail = compute_psi(df_train[c], df_test[c])
        psi_details[c] = detail
        ks_stat, ks_p = stats.ks_2samp(df_train[c].dropna(), df_test[c].dropna())
        if psi < 0.1:
            verdict = '稳定'
        elif psi < 0.25:
            verdict = '轻微偏移（需关注）'
        else:
            verdict = '显著偏移（需重训）'
        psi_rows.append({
            '变量': c,
            '中文名': VAR_CN[c],
            'PSI': round(psi, 5),
            'KS统计量': round(ks_stat, 5),
            'KS p值': f'{ks_p:.2e}',
            '稳定性判定': verdict,
        })
    psi_df = pd.DataFrame(psi_rows).sort_values('PSI', ascending=False).reset_index(drop=True)
    print(psi_df.to_string(index=False))

    max_psi = psi_df['PSI'].max()
    n_unstable = int((psi_df['PSI'] >= 0.1).sum())
    print(f"""
  ── PSI 判定标准 ──
    PSI < 0.10        分布稳定，模型可继续使用
    0.10 ≤ PSI < 0.25 轻微偏移，需要关注并排查原因
    PSI ≥ 0.25        显著偏移，必须重训或重建模型

  ── 本次检验结论 ──
    最大 PSI = {max_psi:.5f}（{psi_df.loc[0, '中文名']}），
    偏移变量数（PSI ≥ 0.1）= {n_unstable} / {len(psi_df)}。
    {'✓ 训练集与测试集特征分布高度一致，第三部分固化的分箱切点可直接用于测试集。'
      if n_unstable == 0 else
      '⚠ 存在分布偏移变量，第三部分的分箱切点需谨慎复用，并优先使用偏移小的变量构建评分卡。'}

  ── 与第四部分的衔接 ──
    本选项的 compute_psi() 可直接复用为模型上线后的监控函数：
      上线前：train（基期） vs test/oot（当期）→ 决定模型可用性；
      上线后：训练期分布（基期） vs 每月实际申请分布 → 月度稳定性报表。
    以 PSI 的**效应量**为主要判断依据，KS 作为辅助参照：
      KS 检验的 p 值对样本量高度敏感——样本量越大，越容易把
      "业务上无关紧要的微小差异"判为统计显著；而 PSI 直接度量分布偏移的幅度，
      更贴近"模型是否还能用"这个业务问题。
""")
    _save_table(scale_df, 'table_train_test_scale.csv')
    _save_table(psi_df, 'table_psi.csv')

    # ── 可视化 ──
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.5))

    ax = axes[0]
    cols = ['green' if p < 0.1 else ('orange' if p < 0.25 else 'red') for p in psi_df['PSI']]
    bars = ax.barh([VAR_CN[c] for c in psi_df['变量']], psi_df['PSI'], color=cols, alpha=0.85,
                   edgecolor='black')
    for b, v in zip(bars, psi_df['PSI']):
        ax.text(v + max(psi_df['PSI']) * 0.02, b.get_y() + b.get_height() / 2, f'{v:.5f}',
                va='center', fontsize=8)
    ax.axvline(0.1, color='orange', linestyle='--', linewidth=1.5, label='0.1 轻微偏移')
    ax.axvline(0.25, color='red', linestyle='--', linewidth=1.5, label='0.25 显著偏移')
    ax.invert_yaxis()
    ax.set_xlabel('PSI')
    ax.set_title('特征稳定性 PSI（训练集为基期）', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='x')
    ax.set_xlim(0, max(max(psi_df['PSI']) * 1.35, 0.12))

    ax = axes[1]
    top_c = psi_df.loc[0, '变量']
    detail = psi_details[top_c]
    x = np.arange(len(detail))
    ax.bar(x - 0.2, detail['训练集占比'] * 100, 0.4, label='训练集', color='steelblue', alpha=0.85)
    ax.bar(x + 0.2, detail['测试集占比'] * 100, 0.4, label='测试集', color='coral', alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([str(s)[:26] for s in detail['箱']], rotation=60, ha='right', fontsize=7)
    ax.set_ylabel('箱内样本占比 (%)')
    ax.set_title(f'PSI 最大变量「{VAR_CN[top_c]}」的箱分布对比（PSI = {psi_df.loc[0, "PSI"]:.5f}）',
                 fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('训练集 / 测试集分布一致性检验', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    _finish_figure(fig, 'fig09_train_test_psi.png')

    return psi_df


# ─────────────────── 选项 8：数据清洗与建模数据集输出 ───────────────────

def show_cleaning_and_export(df_train, df_test):
    """选项8：分层划分 → 清洗 → 导出供第三/四部分使用的建模数据集

    核心设计：cs-test.csv 无违约标签，无法评估模型；因此先把原训练集
    按标签分层划分为 70% 建模训练集 + 30% 内部测试集（固定随机种子），
    清洗参数只在 70% 建模训练集上估计，再应用到全部三份数据。
    """
    _hr("步骤 1：训练集内部分层划分（解决 cs-test 无标签问题）")
    print("""
  背景：cs-test.csv 的 SeriousDlqin2yrs 全为空，无法用于模型评估。
  方案：从原训练集中分层划出 30% 作为"内部测试集"，
        第四部分 XGBoost 的 KS / AUC / PSI 等指标全部在它上面计算；
        cs-test.csv 仅保留两个用途 —— 分布一致性检查（选项 7）与最终预测输出。
""")
    df_mtrain, df_valid = _stratified_split(df_train)
    rate_full = df_train[TARGET].mean()
    rate_mtrain = df_mtrain[TARGET].mean()
    rate_valid = df_valid[TARGET].mean()
    print(f"  {'数据集':<18s}{'样本数':>10s}{'违约数':>10s}{'违约率':>12s}")
    print("  " + "-" * 52)
    print(f"  {'原始训练集（全量）':<18s}{len(df_train):>10,}{int(df_train[TARGET].sum()):>10,}"
          f"{rate_full:>12.4%}")
    print(f"  {'└ 建模训练集 70%':<18s}{len(df_mtrain):>10,}{int(df_mtrain[TARGET].sum()):>10,}"
          f"{rate_mtrain:>12.4%}")
    print(f"  {'└ 内部测试集 30%':<18s}{len(df_valid):>10,}{int(df_valid[TARGET].sum()):>10,}"
          f"{rate_valid:>12.4%}")
    print(f"""
  校验：分层抽样后两份数据违约率最大偏差 = {abs(rate_mtrain - rate_valid):.4%}
        （固定 random_state={SPLIT_SEED}，划分可复现）

  ⚠ 防泄露关键：划分发生在清洗之前 —— 接下来的清洗参数（中位数、截断阈值）
    只允许在 70% 建模训练集上估计，内部测试集与 cs-test 均为"纯接收方"。
""")

    _hr("步骤 2：在建模训练集（70%）上估计清洗参数")
    params = fit_cleaning_params(df_mtrain)
    for k, v in params.items():
        print(f"  {k:<22s} = {v:,.4f}")

    _hr("步骤 3：应用清洗规则（建模训练 / 内部测试 / 无标签测试）")
    log = {}
    mtrain_clean = apply_cleaning(df_mtrain, params, log=log)
    valid_clean = apply_cleaning(df_valid, params)
    test_clean = apply_cleaning(df_test, params)
    print(f"  {'清洗动作（建模训练集）':<34s}{'影响记录数':>12s}")
    print("  " + "-" * 48)
    for k, v in log.items():
        print(f"  {k:<34s}{v:>12,}")

    _hr("步骤 4：清洗后校验")
    flag_cols_all = [c for c in mtrain_clean.columns if c.endswith('_flag')]
    fill_cols_all = [c for c in mtrain_clean.columns if c.endswith('_fill')]
    print("  新增标志位（非零数量 = 被该规则标记的样本数，建模训练集）：")
    for c in flag_cols_all:
        print(f"    · {c:<32s} {int((mtrain_clean[c] != 0).sum()):>8,}")
    print("  新增插补列（缺失数量应为 0）：")
    for c in fill_cols_all:
        print(f"    · {c:<32s} 缺失 {int(mtrain_clean[c].isna().sum()):>5d}  "
              f"中位数 {mtrain_clean[c].median():,.1f}")

    print("\n  清洗后关键统计（建模训练集）：")
    checks = [
        ('额度使用率最大值', mtrain_clean['RevolvingUtilizationOfUnsecuredLines'].max()),
        ('负债率最大值', mtrain_clean['DebtRatio'].max()),
        ('逾期90天以上最大值', mtrain_clean['NumberOfTimes90DaysLate'].max()),
        ('年龄最小值', mtrain_clean['age'].min()),
        ('受抚养人数最大值', mtrain_clean['NumberOfDependents_fill'].max()),
        ('月收入填充列缺失数', int(mtrain_clean['MonthlyIncome_fill'].isna().sum())),
        ('受抚养人填充列缺失数', int(mtrain_clean['NumberOfDependents_fill'].isna().sum())),
    ]
    for k, v in checks:
        print(f"    {k:<22s}: {v:,.4f}" if isinstance(v, float) else f"    {k:<22s}: {v}")

    print(f"\n  建模训练集仍有缺失的原始列: "
          f"{ {c: int(mtrain_clean[c].isna().sum()) for c in mtrain_clean.columns if mtrain_clean[c].isna().any()} }")
    print("""
  ── 说明 ──
    MonthlyIncome / NumberOfDependents 原始列刻意保留 NaN：
      线性模型与评分卡使用 *_fill（中位数填充）+ *_isna_flag；
      XGBoost 使用原始列让树模型自行处理缺失（通常优于填充）。
""")

    _hr("步骤 5：导出建模数据集")
    # 统一列顺序：原始特征 → 插补列 → 标志位 → 标签
    flag_cols = ['late_special_flag', 'RU_over_limit_flag', 'DebtRatio_unreliable_flag',
                 'Income_isna_flag', 'Income_is_zero_flag', 'Dependents_isna_flag',
                 'age_isna_flag']
    fill_cols = ['MonthlyIncome_fill', 'NumberOfDependents_fill']
    order = [c for c in FEATURE_COLS] + fill_cols + flag_cols + [TARGET]
    order = [c for c in order if c in mtrain_clean.columns]

    _ensure_dirs(DATA_DIR)
    mtrain_out = mtrain_clean[order]
    valid_out = valid_clean[order]
    test_out = test_clean[order]
    mtrain_path = os.path.join(DATA_DIR, 'credit_train_model.csv')
    valid_path = os.path.join(DATA_DIR, 'credit_valid_model.csv')
    test_path = os.path.join(DATA_DIR, 'credit_test_clean.csv')
    mtrain_out.to_csv(mtrain_path, encoding='utf-8-sig')
    valid_out.to_csv(valid_path, encoding='utf-8-sig')
    test_out.to_csv(test_path, encoding='utf-8-sig')
    print(f"  [数据已保存] {mtrain_path}")
    print(f"                {mtrain_out.shape[0]:,} × {mtrain_out.shape[1]}"
          f"   —— 建模训练集（70%），第三/四部分在此拟合模型")
    print(f"  [数据已保存] {valid_path}")
    print(f"                {valid_out.shape[0]:,} × {valid_out.shape[1]}"
          f"   —— 内部测试集（30%，带标签），第四部分 XGBoost 在此计算 KS/AUC")
    print(f"  [数据已保存] {test_path}")
    print(f"                {test_out.shape[0]:,} × {test_out.shape[1]}"
          f"   —— 无标签测试集（cs-test 清洗版），仅供分布检查与最终预测")

    _hr("步骤 6：给第三/四部分的接口约定")
    print(f"""
  1) 建模变量清单（get_model_feature_cols()）：
     {', '.join(get_model_feature_cols())}

  2) 数据划分（已在本选项完成并落盘，下游直接加载即可）：
     · credit_train_model.csv  —— 建模训练集（70%，分层抽样，带标签）：
       第三部分评分卡与第四部分 XGBoost 的拟合、超参数搜索、交叉验证都在此进行；
     · credit_valid_model.csv  —— 内部测试集（30%，带标签）：
       只用于"最终一次性"评估（KS / AUC / 混淆矩阵 / 评分刻度检验），不参与任何训练；
     · credit_test_clean.csv   —— cs-test 清洗版（无标签）：
       不能用于评估，只用于分布一致性检查（PSI）与答题提交的预测输出。
     · 划分固定 random_state={SPLIT_SEED}，重复运行本选项结果不变，
       保证第三、四部分各自加载时拿到完全相同的样本。

  3) 全流程一致性要求（防止信息泄露）：
     · 本导出中的缺失填充值、异常截断阈值，全部只在 70% 建模训练集上估计；
     · 第三部分的分箱切点、WOE 映射表同理 —— 只用 credit_train_model.csv 估计，
       再原样应用到内部测试集与无标签测试集；
     · 需要序列化的对象建议统一存为 dict/pickle，
       在第三、四部分 import 复用，避免多处重复定义导致规则漂移。

  4) 标签与因果推断：
     · 本数据集无"提额"处理变量、无时间维度，
       第六部分的倾向得分模型必须在报告中明确说明处理变量 D 的构造方式
       与其可识别性假设，不能把预测性结论直接当作因果结论。
""")
    return mtrain_out, valid_out, test_out, params


# ─────────────────── 选项 9：完整探索结论摘要 ───────────────────

def show_summary(df_train, df_test):
    """选项9：汇总数据探索阶段的全部结论，并对后续部分给出结论性指引"""
    _hr("第二部分 数据准备与探索性分析 —— 完整结论")

    n = len(df_train)
    y = df_train[TARGET]
    n_bad = int(y.sum())
    bad_rate = y.mean()
    n_special = int((df_train[LATE_COLS] >= 90).any(axis=1).sum())
    n_ru_over = int((df_train['RevolvingUtilizationOfUnsecuredLines'] > 1).sum())
    n_age_bad = int(((df_train['age'] < 18) | (df_train['age'] > 100)).sum())
    n_inc0 = int((df_train['MonthlyIncome'] == 0).sum())
    dr = df_train['DebtRatio']
    zero_and_na = int(((dr == 0) & df_train['MonthlyIncome'].isna()).sum())
    # 代表性极端值对比：逾期30-59天次数 与 逾期90天以上次数 的 Pearson 相关
    r_late = float(df_train[LATE_COLS[0]].corr(df_train[LATE_COLS[2]]))

    iv_rows = []
    for c in FEATURE_COLS:
        _, iv, _ = _woe_iv_table(df_train[c], y, n_bins=10)
        if iv == iv:
            iv_rows.append((c, iv))
    iv_rows.sort(key=lambda t: -t[1])

    psi_rows = []
    for c in FEATURE_COLS:
        psi, _ = compute_psi(df_train[c], df_test[c])
        psi_rows.append((c, psi))
    psi_rows.sort(key=lambda t: -t[1])

    print(f"""
  1. 数据规模与结构
  ─────────────────────────────────────────────
    · 训练集 {n:,} × 11（含标签），测试集 {len(df_test):,} × 11（无标签）
    · 变量结构：1 个二分类标签 + 4 个连续型 + 6 个计数型
    · 数据为**横截面**结构，不含时间维度与处理变量 →
      第五部分"固定效应"需改用可替代的识别策略（分组虚拟变量/倾向得分匹配），
      第六部分"提额策略效应"的处理变量需基于业务规则构造并在报告中论证识别假设。

  2. 目标变量：中度类别不平衡
  ─────────────────────────────────────────────
    · 违约 {n_bad:,} 条（{bad_rate * 100:.3f}%），正常 {n - n_bad:,} 条（{(1 - bad_rate) * 100:.3f}%）
    · 好坏比 ≈ {(1 - bad_rate) / bad_rate:.2f} : 1，基准违约率 p0 = {bad_rate:.6f}
    · 结论：不可使用准确率作为评估指标，
      第四部分采用 AUC / KS / Lift，第七部分样本量估算以 p0 为基准。

  3. 缺失值
  ─────────────────────────────────────────────
    · MonthlyIncome 缺失 {int(df_train['MonthlyIncome'].isna().sum()):,} 条（{df_train['MonthlyIncome'].isna().mean() * 100:.2f}%），
      NumberOfDependents 缺失 {int(df_train['NumberOfDependents'].isna().sum()):,} 条（{df_train['NumberOfDependents'].isna().mean() * 100:.2f}%）
    · 处理：不删除样本；评分卡用中位数填充 + 缺失指示变量，XGBoost 保留原始缺失

  4. 数据质量问题（均已给出处理方案并落地到清洗函数）
  ─────────────────────────────────────────────
    · 逾期次数特殊编码 96/98      : {n_special:,} 条 → 截断为 96 + late_special_flag
    · 年龄异常（<18 或 >100）      : {n_age_bad} 条 → 置空后中位数填充
    · 额度使用率越界（>1）         : {n_ru_over:,} 条 → 截断到 1 + RU_over_limit_flag
    · 负债率不可靠（=0 且收入缺失）: {zero_and_na:,} 条 → DebtRatio_unreliable_flag + 右尾截断
    · 月收入为 0                   : {n_inc0:,} 条 → 置空后中位数填充 + Income_is_zero_flag
    · 受抚养人数 > 10              : {int((df_train['NumberOfDependents'] > 10).sum())} 条 → 截断到 10

  5. 分布形态与共线性
  ─────────────────────────────────────────────
    · 连续型变量普遍严重右偏、长尾（额度使用率、负债率、收入尤甚）→ 建模需变换或分箱
    · 三个逾期次数变量在秩层面只有中等关联（Spearman ρ ≈ 0.25~0.30），
      但 Pearson 相关高达 {r_late:.4f} —— 该虚高完全由 {n_special} 条 96/98 特殊编码记录造成；
      ⇒ 判断共线性必须用 Spearman，Pearson 在本数据集上不可靠
    · 对 OLS：需报告 VIF 并先做 96/98 截断，否则会同时产生高杠杆点与伪共线性
    · 对 XGBoost：可直接保留全部变量（树模型不敏感），但 SHAP 归因会在共线变量间分摊

  6. 变量信号强度（等频 10 箱 IV 粗筛，正式分箱在第三部分完成）
  ─────────────────────────────────────────────
""" + "\n".join([
        f"    {i + 1:>2d}. {VAR_CN[c]:<16s} IV = {iv:.4f}   [{_iv_strength(iv)}]"
        for i, (c, iv) in enumerate(iv_rows)
    ]) + f"""

    · IV ≥ 0.02 的变量共 {sum(1 for _, iv in iv_rows if iv >= 0.02)} 个，建议全部进入第三部分；
    · IV > 0.5 的变量需对照分箱数判断：箱数少（2~3 箱）属真实强信号，
      箱数多且每箱占比小时才是分箱过细导致的虚高，须在正式分箱时限制最小箱占比。

  7. 训练集 / 测试集一致性
  ─────────────────────────────────────────────
""" + "\n".join([
        f"    {i + 1:>2d}. {VAR_CN[c]:<16s} PSI = {psi:.5f}   [{'稳定' if psi < 0.1 else '需关注'}]"
        for i, (c, psi) in enumerate(psi_rows[:6])
    ]) + f"""

    · 最大 PSI = {psi_rows[0][1]:.5f}
    · 结论：{'训练集与测试集同分布，第三部分固化的分箱切点与评分卡可直接应用。'
              if psi_rows[0][1] < 0.1 else '存在分布偏移，分箱切点需谨慎复用。'}

  8. 交付物与衔接
  ─────────────────────────────────────────────
    已输出（output/exploratory analysis/ 下按类型分目录）：
      · data/credit_train_model.csv / data/credit_valid_model.csv —— 建模训练集（70%）与
        内部测试集（30%），由原训练集分层划分得到（cs-test 无标签，
        第四部分 XGBoost 的 KS / AUC / PSI 在 credit_valid_model.csv 上计算）
      · data/credit_test_clean.csv                      —— cs-test 清洗版（无标签，
        仅供分布检查与最终预测输出）
      · tables/table_data_dictionary.csv                —— 数据字典
      · tables/table_missing_summary.csv                —— 缺失值汇总
      · tables/table_quality_issues.csv                 —— 数据质量问题清单
      · tables/table_descriptive_stats.csv              —— 描述性统计
      · tables/table_high_corr_pairs.csv / table_corr_with_target.csv —— 相关性与单变量判别力
      · tables/table_pearson_spearman_divergence.csv    —— 极端值对相关系数的影响诊断
      · tables/table_iv_rough.csv + table_iv_detail_*.csv —— IV 粗筛与分箱明细
      · tables/table_train_test_scale.csv / table_psi.csv —— 分布一致性与 PSI
      · figs/fig01 ~ fig09                              —— 全部探索图表

    注：表格默认不落盘（SAVE_TABLES = False），置为 True 后写入 tables/；
        图像由 SAVE_FIGURES 控制，写入 figs/。

    下一步（第三部分：计量经济学基线 OLS + WOE/IV + 逻辑回归评分卡）：
      ① 用 IV 粗筛结果圈定候选变量，在 credit_train_model.csv（70% 建模训练集）
        上做最优分箱并固化切点；
      ② 计算正式 WoE，检验 IV 与 VIF；
      ③ OLS 基线用于解释效应方向与显著性，逻辑回归评分卡用于 PD 校准与分数刻度，
        模型评估统一使用 credit_valid_model.csv（30% 内部测试集）；
      ④ 与第四部分 XGBoost+SHAP 的结论做一致性比对，不一致时由第五部分用 ALE 做第三方验证。
""")

    print("=" * 68)


# ─────────────────── 主函数 ───────────────────

def main():
    """主函数：交互菜单"""
    print("\n" + "=" * 60)
    print("   第二部分：数据准备与探索性分析")
    print("=" * 60)
    print("项目：信用风控双模型框架（XGBoost 预测评分 + 倾向得分加权因果推断）")
    print("数据集：Kaggle Give Me Some Credit（cs-training.csv / cs-test.csv）")
    print("说明：首次运行会读取 15 万行数据，部分选项需计算全部变量的分箱与 PSI，请稍候")

    df_train, df_test = load_data()

    while True:
        print("\n" + "-" * 58)
        print("请选择功能：")
        print("  0 - 数据加载与数据字典（基础信息 / 变量分类 / 变量说明）")
        print("  1 - 目标变量分布与类别不平衡")
        print("  2 - 缺失值诊断（缺失率 / 缺失模式 / 缺失机制检验）")
        print("  3 - 描述性统计与单变量分布")
        print("  4 - 数据质量问题诊断（特殊编码 / 异常值 / 可疑取值）")
        print("  5 - 相关性分析与多重共线性")
        print("  6 - 变量-目标初步关系（分箱违约率 / 单调性 / IV 粗筛）")
        print("  7 - 训练集 vs 测试集分布一致性（PSI / KS）")
        print("  8 - 数据清洗与建模数据集输出（含 70/30 分层划分）")
        print("  9 - 输出完整探索结论摘要")
        print("  a - 依次运行全部选项（0→9）")
        print("  q - 退出程序")
        print("-" * 58)

        choice = input("请输入选项 (0-9/a/q): ").strip().lower()

        if choice == '0':
            show_dataset_overview(df_train, df_test)
        elif choice == '1':
            show_target_distribution(df_train)
        elif choice == '2':
            show_missing_analysis(df_train, df_test)
        elif choice == '3':
            show_descriptive(df_train)
        elif choice == '4':
            show_data_quality(df_train)
        elif choice == '5':
            show_correlation(df_train)
        elif choice == '6':
            show_binning_iv(df_train)
        elif choice == '7':
            show_train_test_consistency(df_train, df_test)
        elif choice == '8':
            show_cleaning_and_export(df_train, df_test)
        elif choice == '9':
            show_summary(df_train, df_test)
        elif choice == 'a':
            show_dataset_overview(df_train, df_test)
            show_target_distribution(df_train)
            show_missing_analysis(df_train, df_test)
            show_descriptive(df_train)
            show_data_quality(df_train)
            show_correlation(df_train)
            show_binning_iv(df_train)
            show_train_test_consistency(df_train, df_test)
            show_cleaning_and_export(df_train, df_test)
            show_summary(df_train, df_test)
        elif choice == 'q':
            print("\n程序已退出。")
            break
        else:
            print("输入无效，请重新输入 (0-9/a/q)")


if __name__ == "__main__":
    main()
