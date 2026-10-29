# -*- coding: utf-8 -*-
"""
第四部分：机器学习模型 —— XGBoost + 交叉验证 + KS/AUC/PSI
信用风控双模型框架（XGBoost 预测评分 + 倾向得分加权因果推断）

业务定位：
  第二部分固化数据地基，第三部分建立可解释的计量经济学基线（评分卡）。
  本部分在**完全相同的训练/验证划分**上训练 XGBoost，回答一个很具体的问题：
    "用复杂模型换来的判别力提升，值不值得放弃评分卡的可解释性与稳定性？"
  因此本部分的产出不是一个模型，而是一组**可比的证据**：
    ① 与评分卡同口径的 AUC / KS / Lift（同一划分、同一指标实现，差异可直接读）；
    ② 提升是否统计显著（配对 bootstrap 的 ΔAUC 置信区间，而不是只看小数点）；
    ③ 双模型分歧样本清单（交给第五部分做 SHAP/ALE 仲裁、第八部分做策略融合）；
    ④ 特征重要度与 OLS/WoE 方向的一致性对照（第五部分解释工作的入口）。

上游衔接：
  · 数据（第二部分导出，只读）：
      output/exploratory analysis/data/credit_train_model.csv（105,000 拟合与调参）
      output/exploratory analysis/data/credit_valid_model.csv（45,000 内部测试集，一次性评估）
      output/exploratory analysis/data/credit_test_clean.csv （101,503 无标签，仅预测输出）
  · 基线锚点（第三部分导出，只读）：
      output/econometric baseline/data/scorecard_objects.pkl
      → 复用其 woe_map / beta / const / A / B 复算评分卡 PD，得到同口径基准
      → 复用其工具函数（_auc_ks / _risk_decile_table / _to_woe_frame / _apply_bin_spec）
  · 复用第二部分的 _hr / _finish_figure / compute_psi / VAR_CN。

防信息泄露约定（本部分最硬的一条纪律）：
  · 内部测试集 credit_valid_model.csv **只**在选项 5 被评估一次，不参与：
      - 超参数搜索（选项 3 用训练集内部的 StratifiedKFold）
      - 早停（选项 4 用训练集内部再切出的嵌套验证集 NESTED_VALID_RATIO）
      - PD 校准（选项 4 用同一个嵌套验证集拟合 isotonic）
      - 阈值选择（用嵌套验证集的 KS 最大点，而非内部测试集）
  · credit_test_clean.csv 只在选项 8 输出预测，不产生任何评估结论。

缺失与不平衡的路线选择（与第二部分第三节的约定一致）：
  · 缺失：**保留原始缺失值**，由 XGBoost 在分裂时自行学习缺失方向；
    因此不使用 MonthlyIncome_fill / NumberOfDependents_fill，
    也不使用与缺失完全等价的 isna 标志位（20857=20857、2740=2740，重复编码同一信息）。
  · 不平衡：**不做重采样、不设 scale_pos_weight**。AUC/KS 是排序指标，加权不影响排序；
    而加权会破坏 PD 校准，使第八部分的双模型融合与阈值决策失去共同标尺。
    如需偏保守的 PD，用选项 4/5 的 isotonic 校准，而不是动样本权重。

与第三部分"缺失政策"的关系：
  评分卡对可由申请人控制的字段采用 missing → worst（决策分，偏保守）。
  XGBoost 走原始缺失路线，学到的是**历史外生缺失**下的方向；一旦上线后缺失变成
  申请人的可选动作，该方向（见第三部分选项 10 的审计）同样不可依赖。
  故本部分在导出对象里记录这一前提，并在结论中提示按月监控缺失率。

超参数搜索（选项 3）用的是启发式而非纯随机：
  · H1 连续减半：资源维度取 n_estimators，好候选拿到更多树；阶梯同时暴露"树数超过
    峰值后 CV AUC 系统性下降"这一事实（本数据集峰值在 200 棵附近，故上限设为 300）；
  · H2 对数均匀采样：lr / 叶重 / 正则项按倍数尺度采样；
  · H3 一标准误规则：在最优 1 个标准误内选最保守（浅树 + 强正则）的配置；
  · H4 多种子复评：决赛候选换折划分重跑，用可比的均值±标准误做判断；
  · H5 候选池自建：对数均匀 + 去重 + 过滤退化组合 + 注入先验配置。
  HPO_ENGINE='random' 可切回旧的固定树数随机搜索（保留用于对照）。

本文件流程（交互菜单）：
  0  数据与上游基线概览（划分 / 基线锚点 / 特征口径）
  1  特征清单与工程口径（保留缺失 vs 填充列 / 标志位筛选规则）
  2  基线复算：由 pkl 复现评分卡 PD 与 AUC/KS（确认同口径可比）
  3  超参数搜索（RandomizedSearchCV + 分层 K 折，仅用训练集）
  4  最终模型拟合（嵌套验证集早停 + isotonic 校准）
  5  内部测试集一次性评估（AUC/KS/Lift/混淆矩阵/校准/PSI）
  6  双模型对比（配对 bootstrap ΔAUC/ΔKS + 分歧样本清单）
  7  特征重要度与方向对照（gain/cover/weight，交接给第五部分）
  8  导出模型对象与预测结果
  9  完整结论摘要与下游衔接
  10 成本敏感评估（FN/FP 代价不对称：成本最优阈值、固定容量、Δcost 显著性）

  —— 选项 10 的方法论定位（写在最前面，避免误读）——
  AUC / KS / Brier 都是**阈值无关**的排序或校准指标；但业务决策必然落在某个阈值上，
  而"误拒一个好客户"（FP）与"放过一个坏客户"（FN）的代价并不相同。
  所以"模型 A 的 AUC 更高"不等于"部署 A 更划算"：结论会随成本比 c = C_FN / C_FP 变化。
  选项 10 把这件事显式化：给定 c（或给定通过率上限），输出两个模型的成本—阈值曲线、
  成本最优阈值、固定容量下的对比，以及 Δcost 的配对 bootstrap 置信区间。

工具库：xgboost、scikit-learn、pandas、numpy、scipy（matplotlib 惰性加载）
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
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
import xgboost as xgb

warnings.filterwarnings('ignore')

# ─────────────────── 全局配置 ───────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

# ── 输出目录布局（与第二、三部分一致：一级按脚本名，二级按类型）──
SCRIPT_NAME = 'machine learning'
SCRIPT_OUT_DIR = os.path.join(OUTPUT_DIR, SCRIPT_NAME)
FIGURE_DIR = os.path.join(SCRIPT_OUT_DIR, 'figs')      # 图像
TABLE_DIR = os.path.join(SCRIPT_OUT_DIR, 'tables')     # 表格
DATA_DIR = os.path.join(SCRIPT_OUT_DIR, 'data')        # 模型对象与预测结果

PART2_SCRIPT = 'exploratory analysis.py'
PART3_SCRIPT = 'econometric baseline.py'

TRAIN_MODEL_FILE = 'credit_train_model.csv'
VALID_MODEL_FILE = 'credit_valid_model.csv'
TEST_CLEAN_FILE = 'credit_test_clean.csv'
SCORECARD_OBJECT = 'scorecard_objects.pkl'

SEED = 42                 # 全流程随机种子（搜索 / 划分 / bootstrap 共用）
SAVE_FIGURES = True
SAVE_TABLES = True
SAVE_OBJECTS = True
SAVE_DPI = 120
FIG_PREFIX = 'p4_'
ALPHA = 0.05              # 显著性水平（配对 bootstrap 置信区间用）

# ── 双模型分歧的判定口径 ──
# 分歧门槛沿用"风险十分位差"：十分位序号 1 = 风险最高，10 = 风险最低，
# 因此 |XGB十分位 − 评分卡十分位| ≥ DIVERGE_GAP 表示两个模型把同一个客户放进了
# 至少相差三档的风险层，属于实质分歧。
# 但**方向**不能由十分位差的正负来命名（十分位序号越大风险越低，符号与风险高低相反）：
# 早期版本直接用 `dec_x − dec_s ≥ 3` 贴上"XGB更保守"，把整段结论写反了。
# 现在一律用 PD 差（XGB_PD − 评分卡PD）定义方向，十分位差只负责筛选样本。
DIVERGE_GAP = 3

# ── 防信息泄露：内部测试集不参与任何拟合、调参、早停、校准、选阈值 ──
NESTED_VALID_RATIO = 0.15  # 训练集内部再切出的嵌套验证集比例（早停 + 校准 + 选阈值）

# ── 搜索预算（时间与精度的权衡；调小 SEARCH_N_ITER 可显著缩短运行时间）──
# ── 超参数搜索 ──
# HPO_ENGINE = 'heuristic'：连续减半 + 多种子复评 + 一标准误规则（默认，见下方 H1~H5）
# HPO_ENGINE = 'random'   ：旧的 RandomizedSearchCV（固定树数），保留用于对照与复现
HPO_ENGINE = 'heuristic'
SEARCH_N_ITER = 24        # heuristic：候选池规模；random：随机配置数
CV_FOLDS = 3              # 分层 K 折折数（两种引擎共用，仅用训练集）
HPO_MIN_RESOURCES = 100   # 减半搜索的起始树数（"资源"维度 = n_estimators）
HPO_MAX_RESOURCES = 300   # 单个候选能拿到的树数上限（依据见下方「为什么树数上限是 300」）
HPO_FACTOR = 2            # 淘汰比例 1/2 → 阶梯 [100, 200, 300]，峰值正好落在中间一档
HPO_TOP_K = 5             # 进入复评阶段的决赛候选数
HPO_REPEAT_SEEDS = 2      # 复评阶段的额外折划分种子数（多种子降低选择噪声）
HPO_REPEAT_TREES = 300    # 复评阶段固定树数
HPO_ONE_SE = True         # 是否启用一标准误规则（在 1SE 内挑最保守的配置）
N_ESTIMATORS = 500        # 仅 'random' 引擎使用：搜索阶段的固定树数
EARLY_STOPPING_ROUNDS = 50  # 最终拟合的早停耐心
N_BOOT = 1000             # 配对 bootstrap 次数

# ── 并行度：**固定为 1**，为了结果可复现（这不是性能取舍，而是可复现性要求）──
# XGBoost 的 hist 在多个线程上并行累加直方图，浮点求和顺序随线程划分而变化，
# 于是分裂阈值出现极小差异；差异本身微不足道，但早停选的是"验证集 AUC 最高的一轮"，
# 而这条曲线在 250~330 轮之间几乎是平的（实验：最优点 1 个标准误覆盖 9~325 轮，
# AUC(275) 与 AUC(293) 只差 0.000156 = 0.02 个标准误），argmax 会随数值噪声跳动。
# 实测（同一份数据、同一组参数、同一个 seed = 42）：
#     n_jobs = 1  → 293 棵树，内部测试集 AUC 0.865488、KS 0.576010
#     n_jobs = -1 → 275 棵树，内部测试集 AUC 0.865187、KS 0.573448（本机全部核心）
#     n_jobs = 4  → 299 棵树，内部测试集 AUC 0.865328、KS 0.574166
# 三者判别力差异都在 0.0003 以内（统计上无区别），但**树数与全部下游指标**会跟着变：
# 若用 -1，报告里的数字将取决于跑在几核的机器上，换台机器就复现不出来。
# 因此默认串行（HPO 约 3.5 分钟），并把这一条写进结论的"可复现性"一节。
N_JOBS = 1

# 训练必须串行，但**推理不必**：predict / SHAP 都是"每行独立计算"，线程数只影响速度，
# 不改变任何数值（实测同一模型放开线程后 SHAP 值逐位相同，max|diff| = 0）。
# 而 XGBoost 的模型对象会把训练时的 n_jobs 一起存下来，SHAP 的 TreeExplainer 会沿用这个值：
# 若导出时仍是 1，下游第五部分的全局 SHAP 会从 3 秒退化到 49 秒
# （105,000 行实测 3.0s vs 49.3s；20,000 行 8.5s → 0.55s，15 倍）。
# 所以训练完成后调用 _release_inference_threads()，把**已训练好**的模型放开推理线程。
INFER_N_JOBS = -1


# ── 成本敏感评估的参数（选项 10）──
# 口径：把"坏客户"当正类，则
#   FN（假阴性）= 批准了会违约的客户 → 代价 = EAD × LGD（本金 × 违约损失率）
#   FP（假阳性）= 拒绝了不会违约的客户 → 代价 = m（放弃的边际利润）
# 记成本比 c = (EAD×LGD) / m，即"放过一个坏客户相当于几次误拒"；总成本 = c·FN + FP。
# 输出里的"成本/千人"一律以 1 次误拒 = 1 计（相对单位），这样可直接与 c 对照：
# 例如 c=10 时"成本 350/千人"意味着每千人约等于 350 次误拒，或 35 次漏放。
# 参考量级（不是本数据的真实参数，只用于说明 c 的合理区间）：
#     EAD 10 万 × LGD 60% ÷ 边际利润 5 千 → c = 12；÷3 千 → c = 20
COST_C_GRID = [1, 2, 3, 5, 10, 20, 40, 100]   # 敏感性与表格用的成本比网格
COST_C_MAIN = 10               # 主口径（图与主要结论用它）
COST_C_ALT = 20                # 备用口径（并列展示，覆盖"坏账更贵"的业务场景）
COST_CAPACITY = 0.72           # 固定容量对比的通过率（≈ 1 − 文档现行拒绝率 28%）
COST_BOOT = 300                # Δcost 的配对 bootstrap 次数（只要均值差，比 AUC 的 1000 次少）


def _release_inference_threads(model):
    """
    放开已训练模型的推理线程数（只提速，不改数值）。

    必须在**训练结束之后**调用：训练阶段仍由 N_JOBS 控制（串行才能复现），
    对已拟合的模型改 nthread 不会影响树结构，只影响 predict / pred_contrib 的并行度。
    """
    try:
        model.n_jobs = INFER_N_JOBS
        booster = model.get_booster()
        booster.set_param({'nthread': INFER_N_JOBS})
    except Exception:
        pass
    return model


# ── 为什么树数上限是 300、阶梯是 [100, 200, 300]（实测依据）──
# 数据：105,000 条建模训练集，3 折分层 CV（fold seed = 42），决赛 5 个候选。
#   · 每个候选的 CV AUC 都在 **200 棵树附近见顶**，此后单调下降；300 → 900 的变化为：
#       候选 9  −0.0011 | 候选 21 −0.0030 | 候选 6 −0.0031 | 候选 20 −0.0038 | 候选 16 −0.0041
#     五个候选**全部同向**，平均 −0.0030（跨候选标准误 0.0005，t ≈ 6）→ 系统性过拟合，
#     不是抖动。
#   · 用"每折早停"（折内再切 15% 选树数）做诚实估计：平均最优树数只有 106~170 棵
#     （各折 75~252），与 200 棵的峰值互相印证；相对固定 900 棵可拿回 +0.0013 ~ +0.0043。
#   · 机制：本数据只有 13 个变量、正例率 6.7%、每折仅约 2,339 个正例，信息量本身有限
#     （第三部分评分卡只用 7 个变量 26 条规则就到 AUC 0.8517）；同时 XGBoost 最小化的
#     logloss 被 93.3% 的多数类主导，树继续增加主要在压低多数类损失，而被 AUC 衡量的
#     少数类排序质量反而退化。共线变量（三个逾期次数 Pearson 0.98）也给了更多
#     "按折特有方式分裂"的机会。
#   · 噪声底（判断"多小算没差别"的基准）：单折 AUC 标准误 ≈ 0.0049、3 折均值 ≈ 0.0028
#     （Hanley-McNeil，2,339 正例 / 32,660 负例）；而决赛 5 个候选在 300 棵时的极差
#     只有 0.0008 = 标准误的 29% → 它们统计上并列，这正是 H3 一标准误规则存在的前提。
# 因此：上限 900 → 300，并把淘汰比例设为 1/2，使阶梯为 [100, 200, 300]，
# 让实测峰值（200 棵）恰好落在中间一档上 —— 阶梯曲线自己就能显示"先升后降"，
# 而不会把峰值夹在两档之间。
# 预算影响：减半部分 27,900 → 19,800 棵树（−29%）；含复评合计 41,400 → 33,300（−20%）；
# 且决赛评分树数（300）与复评树数 HPO_REPEAT_TREES（300）一致，不再"在过度训练的
# 预算上做晋级决策"。若想更省，把 HPO_FACTOR 改回 3 即得阶梯 [100, 300]，减半部分再省 27%。
# 想恢复旧行为：HPO_MAX_RESOURCES = 900、HPO_FACTOR = 3。

# ── 特征口径 ──
# 10 个原始变量：保留 NaN（MonthlyIncome / NumberOfDependents），交给树模型原生处理
BASE_COLS = [
    'RevolvingUtilizationOfUnsecuredLines', 'age', 'DebtRatio', 'MonthlyIncome',
    'NumberOfTime30-59DaysPastDueNotWorse', 'NumberOfTime60-89DaysPastDueNotWorse',
    'NumberOfTimes90DaysLate', 'NumberOfOpenCreditLinesAndLoans',
    'NumberRealEstateLoansOrLines', 'NumberOfDependents',
]
# 3 个结构标志位：承载"清洗过程发生过什么"，无法从清洗后的取值反推，故必须保留
FLAG_COLS = ['late_special_flag', 'RU_over_limit_flag', 'DebtRatio_unreliable_flag']

# 明确剔除的列及理由（写进代码，避免下一个人重新纠结）
EXCLUDED_COLS = {
    'MonthlyIncome_fill': '中位数填充列：与"保留原始缺失"的路线冲突，且与 MonthlyIncome 同源',
    'NumberOfDependents_fill': '同上',
    'Income_isna_flag': '与 MonthlyIncome 的 NaN 完全等价（20857 = 20857），树模型原生识别缺失',
    'Dependents_isna_flag': '与 NumberOfDependents 的 NaN 完全等价（2740 = 2740）',
    'Income_is_zero_flag': '与 MonthlyIncome == 0 完全等价（1121 = 1121），取值本身已承载该信息',
    'age_isna_flag': '频率 0.000076 远低于 0.001 阈值，等价于噪声（第三部分用同一阈值剔除）',
}
FLAG_MIN_FREQ = 0.001     # 与第三部分 FLAG_MIN_FREQ 保持一致的标志位频率门槛

FEATURE_COLS = BASE_COLS + FLAG_COLS      # 13 个入模特征

# 随机搜索空间
PARAM_DIST = {
    'max_depth': [3, 4, 5, 6, 8],
    'learning_rate': [0.02, 0.03, 0.05, 0.08, 0.12],
    'subsample': [0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'min_child_weight': [1, 5, 10, 20],
    'reg_lambda': [1.0, 2.0, 5.0, 10.0, 20.0],
    'reg_alpha': [0.0, 0.1, 1.0, 5.0],
    'gamma': [0.0, 0.1, 0.5, 1.0],
}


# ─────────────────── 复用上游（第二、三部分）工具函数 ───────────────────

def _load_sibling(filename, modname):
    """
    按路径加载同目录下的上游脚本（文件名含空格，无法用常规 import 语句）。

    上游模块级只有常量与函数定义，且有 __main__ 守卫，不会触发其交互菜单。
    """
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"未找到上游脚本：{path}\n本部分复用其数据路径、工具函数与评分卡对象，"
            "请保持三个脚本位于同一目录。")
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    with contextlib.redirect_stdout(io.StringIO()):     # 上游模块级不应有输出
        spec.loader.exec_module(mod)
    return mod


P2 = _load_sibling(PART2_SCRIPT, 'credit_risk_part2')
P3 = _load_sibling(PART3_SCRIPT, 'credit_risk_part3')

# 版本契约：上游接口缺失时立刻给出可读报错，而不是跑到一半抛 AttributeError
_P2_REQUIRED = ['_hr', '_finish_figure', '_get_plt', '_LazyPyplot', 'quiet',
                'compute_psi', 'VAR_CN', 'TARGET', 'DATA_DIR']
_P3_REQUIRED = ['_auc_ks', '_risk_decile_table', '_to_woe_frame', '_apply_bin_spec', '_pct',
                'EXPECTED_SIGN']
for _mod, _name, _need in [(P2, PART2_SCRIPT, _P2_REQUIRED), (P3, PART3_SCRIPT, _P3_REQUIRED)]:
    _miss = [n for n in _need if not hasattr(_mod, n)]
    if _miss:
        raise RuntimeError(
            f"上游脚本版本不匹配：{_name} 缺少 {', '.join(_miss)}。\n"
            "三个脚本需同步更新（勿与备份里的旧版本混用）。")
if 'out_dir' not in inspect.signature(P2._finish_figure).parameters:
    raise RuntimeError(
        f"上游脚本版本过旧：{PART2_SCRIPT} 的 _finish_figure 不支持 out_dir 参数。\n"
        "第四部分需要把图写入 output/machine learning/figs/，请使用配套的最新版本。")

_hr = P2._hr
_pct = P3._pct
VAR_CN = P2.VAR_CN
TARGET = P2.TARGET
ID_COL = P2.ID_COL

# 数据集按"产出者"归口：由第二部分导出，故从其 data/ 读取
PART2_DATA_DIR = getattr(P2, 'DATA_DIR', OUTPUT_DIR)
P3_SCRIPT_NAME = getattr(P3, 'SCRIPT_NAME', 'econometric baseline')
PART3_DATA_DIR = os.path.join(OUTPUT_DIR, P3_SCRIPT_NAME, 'data')
PART3_TABLE_DIR = os.path.join(OUTPUT_DIR, P3_SCRIPT_NAME, 'tables')

# ── matplotlib 惰性加载 ──
# 本部分（下游）不再直接 import matplotlib：复用上游的惰性代理，只有真正出图时才触发导入。
# 因此只跑表格类选项时，整个过程不会加载绘图库；中文字体设置仍由上游统一负责。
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
    """固化对象（模型 + 特征口径 + 参数 + 指标），供第五、八部分复用"""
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


def _rank_auc(y, p):
    """
    秩公式 AUC（Mann-Whitney U），并列值取平均秩。

    与 sklearn.metrics.roc_auc_score 数值等价，但在 bootstrap 中快一个量级
    （1000 次重抽只需秒级）。选项 2 会做一次一致性校验。
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    r = stats.rankdata(p)
    n1, n0 = float(y.sum()), float(len(y) - y.sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _ks(y, p):
    """KS 统计量（坏客户累计占比与好客户累计占比的最大间距）"""
    d = pd.DataFrame({'y': np.asarray(y, dtype=float),
                      'p': np.asarray(p, dtype=float)}).dropna()
    if d.empty:
        return np.nan
    d = d.sort_values('p', ascending=False)
    n_bad, n_good = float(d['y'].sum()), float((1 - d['y']).sum())
    if n_bad == 0 or n_good == 0:
        return np.nan
    gap = d['y'].cumsum() / n_bad - (1 - d['y']).cumsum() / n_good
    return float(gap.abs().max())


def _ks_cutoff(y, p):
    """KS 最大点对应的 PD 阈值（把连续 PD 转成拒绝/通过决策）"""
    d = pd.DataFrame({'y': np.asarray(y, dtype=float),
                      'p': np.asarray(p, dtype=float)}).sort_values('p', ascending=False)
    d = d.reset_index(drop=True)
    n_bad, n_good = float(d['y'].sum()), float((1 - d['y']).sum())
    gap = (d['y'].cumsum() / n_bad - (1 - d['y']).cumsum() / n_good).abs()
    return float(d['p'].iloc[int(gap.idxmax())])


def _psi_str(train_s, test_s):
    """PSI 单行文本（复用第二部分 compute_psi，保持与第三部分同口径）"""
    psi, _ = P2.compute_psi(pd.Series(train_s), pd.Series(test_s))
    tag = '稳定' if psi < 0.1 else ('轻微偏移' if psi < 0.25 else '显著偏移')
    return f"{psi:.5f}（{tag}）"


# ─────────────────── 数据与上游基线加载 ───────────────────

def _model_file(filename):
    """定位第二部分导出的建模数据集：新布局优先，output/ 根目录回退"""
    return _first_existing([os.path.join(PART2_DATA_DIR, filename),
                            os.path.join(OUTPUT_DIR, filename)])


def load_data(verbose=True):
    """
    加载第二部分导出的三个建模数据集。

    本部分不做任何清洗与划分，只消费第二部分固化好的 CSV：
    同一份划分是"评分卡 vs XGBoost 可比"的前提。
    """
    paths = {
        'train': _model_file(TRAIN_MODEL_FILE),
        'valid': _model_file(VALID_MODEL_FILE),
        'test': _model_file(TEST_CLEAN_FILE),
    }
    if any(v is None for v in paths.values()):
        raise FileNotFoundError(
            "未找到第二部分导出的建模数据集，请先运行 exploratory analysis.py 的选项 8。\n"
            f"期望位置：{PART2_DATA_DIR}")
    df_train = pd.read_csv(paths['train'], index_col=0)
    df_valid = pd.read_csv(paths['valid'], index_col=0)
    df_test = pd.read_csv(paths['test'], index_col=0)

    if verbose:
        print("建模数据集加载成功！")
        print(f"  建模训练集: {os.path.basename(paths['train'])}  →  {df_train.shape}"
              f"  违约率 {_pct(df_train[TARGET].mean())}")
        print(f"  内部测试集: {os.path.basename(paths['valid'])}  →  {df_valid.shape}"
              f"  违约率 {_pct(df_valid[TARGET].mean())}")
        print(f"  无标签测试: {os.path.basename(paths['test'])}    →  {df_test.shape}"
              f"  （标签全空，仅用于预测输出）")
        print("  说明：划分与清洗规则由第二部分固化，本部分不再改动样本。")
    return df_train, df_valid, df_test


def load_scorecard(verbose=True):
    """
    加载第三部分固化的评分卡对象（可选依赖）。

    存在 → 用于建立"同口径基线锚点"与双模型对比；
    不存在 → 本部分仍可独立运行，只是选项 2/6 降级为提示。
    """
    path = _first_existing([os.path.join(PART3_DATA_DIR, SCORECARD_OBJECT),
                            os.path.join(OUTPUT_DIR, SCORECARD_OBJECT)])
    if path is None:
        if verbose:
            print("  ⚠ 未找到 scorecard_objects.pkl（第三部分选项 8 的产物）。")
            print("    本部分仍可运行，但选项 2 的基线锚点与选项 6 的双模型对比将不可用。")
        return None, None
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    need = {'meta', 'woe_map', 'vars', 'beta', 'const', 'metrics'}
    lack = need - set(obj.keys())
    if lack:
        raise RuntimeError(f"评分卡对象缺少字段 {sorted(lack)}，请重新运行第三部分选项 8。")
    if verbose:
        print(f"  已载入第三部分评分卡对象：{path}")
        print(f"    · 缺失政策：{obj['meta'].get('missing_policy')}"
              f"（{obj['meta'].get('missing_policy_note', '')}）")
        print(f"    · 变量数 {len(obj['vars'])}，内部测试集基线 "
              f"AUC = {obj['metrics']['valid_auc']:.5f}、KS = {obj['metrics']['valid_ks']:.5f}")
    return obj, path


def scorecard_pd(obj, df):
    """
    由固化的评分卡对象复算 PD 与信用分数（不重新拟合，只套用规则）。

    与第三部分 _predict_pd_score 等价：z = const + Σ β·WoE，PD = 1/(1+e^-z)。
    """
    A = float(obj['meta']['score_config']['A'])
    B = float(obj['meta']['score_config']['B'])
    Xw = P3._to_woe_frame(df, obj['woe_map'], obj['vars'])
    beta = np.array([obj['beta'][v] for v in obj['vars']], dtype=float)
    z = float(obj['const']) + Xw.values.astype(float) @ beta
    pd_hat = 1.0 / (1.0 + np.exp(-z))
    score = A - B * z
    return pd_hat, score


# ─────────────────── 特征工程 ───────────────────

def build_features(df, verbose=False):
    """
    构建入模特征矩阵：原始变量保留 NaN，附加三个无法反推的结构标志位。

    不做填充、不做标准化（树模型对单调变换不敏感），保持"数据原貌 + 少量元信息"。
    """
    cols = list(FEATURE_COLS)
    X = df[cols].astype(float).copy()
    if verbose:
        miss = ', '.join(f'{c}({int(X[c].isna().sum()):,})' for c in cols if X[c].isna().any())
        print(f"  特征矩阵 {X.shape}；含缺失的列：{miss or '无'}")
    return X


def _nested_split(df, verbose=False):
    """
    在训练集内部再切出一份嵌套验证集（按标签分层）。

    用途：早停、isotonic 校准、KS 阈值选择。
    这三件事都必须发生在训练集内部 —— 内部测试集只允许被评估一次。
    """
    idx = np.arange(len(df))
    strat = df[TARGET].astype(int).values
    i_tr, i_va = train_test_split(idx, test_size=NESTED_VALID_RATIO,
                                  random_state=SEED, stratify=strat)
    sub_tr, sub_va = df.iloc[i_tr], df.iloc[i_va]
    if verbose:
        print(f"  训练集 {len(df):,} → 嵌套拟合集 {len(sub_tr):,} + "
              f"嵌套验证集 {len(sub_va):,}（{_pct(NESTED_VALID_RATIO, 0)}，分层，seed={SEED}）")
        print(f"    违约率：拟合集 {_pct(sub_tr[TARGET].mean(), 3)}、"
              f"验证集 {_pct(sub_va[TARGET].mean(), 3)}")
    return sub_tr, sub_va


def _new_model(**params):
    """构造 XGBClassifier：统一 tree_method / 评估指标 / 线程 / 随机种子"""
    cfg = dict(n_estimators=N_ESTIMATORS, tree_method='hist', eval_metric='auc',
               n_jobs=N_JOBS, random_state=SEED)
    cfg.update(params)
    return xgb.XGBClassifier(**cfg)


# ─────────────────── 选项 0：概览 ───────────────────

def show_overview(df_train, df_valid, df_test, card_obj):
    """选项0：确认数据划分、上游基线锚点与特征口径，明确本部分的分析边界"""
    _hr("第四部分：XGBoost 建模概览")

    rows = []
    for name, df in [('建模训练集', df_train), ('内部测试集', df_valid), ('无标签测试集', df_test)]:
        y = df[TARGET]
        rows.append({
            '数据集': name, '样本数': f"{len(df):,}",
            '违约数': f"{int(y.sum()):,}" if y.notna().all() else '—',
            '违约率': _pct(y.mean(), 3) if y.notna().all() else '无标签',
            '本部分用途': {'建模训练集': 'K 折调参 + 嵌套早停 + 校准',
                           '内部测试集': '一次性评估（不参与任何拟合）',
                           '无标签测试集': '仅输出预测概率'}[name],
        })
    print(pd.DataFrame(rows).to_string(index=False))

    _hr("基线锚点（第三部分评分卡，读自 scorecard_objects.pkl）")
    if card_obj is None:
        print("  未找到评分卡对象，本次无法给出同口径基线；建议先运行第三部分选项 8。")
        base_auc = np.nan
    else:
        base_auc = float(card_obj['metrics']['valid_auc'])
        base_ks = float(card_obj['metrics']['valid_ks'])
        print(f"  评分卡（缺失政策 = {card_obj['meta'].get('missing_policy')}）："
              f"内部测试集 AUC = {base_auc:.5f}、KS = {base_ks:.5f}、"
              f"分数 PSI = {card_obj['metrics']['score_psi']:.5f}")
        print("  参照标准（行业经验）：AUC 0.7~0.8 良好、>0.8 优秀；KS 0.4~0.6 良好、>0.6 优秀。")

    base_txt = f"（当前基线 AUC = {base_auc:.5f}）" if base_auc == base_auc else ""
    print(f"""
  ── 本部分要回答的问题 ──
    ① XGBoost 在同一划分上的 AUC/KS 能否超过评分卡基线 {base_txt}？
    ② 若超过，提升是否**统计显著**（配对 bootstrap 的 ΔAUC 95% 置信区间是否跨 0）？
       若不能显著超越，说明引入复杂模型不值得 —— 这是模型治理上很重要的一条结论。
    ③ 两个模型在哪些样本上分歧最大，这些样本的真实违约率如何（交给第五部分仲裁）？

  ── 分析边界 ──
    · 超参数搜索、早停、PD 校准、阈值选择全部发生在训练集内部
      （嵌套验证集比例 {_pct(NESTED_VALID_RATIO, 0)}，seed = {SEED}）；
    · 内部测试集只在选项 5 被评估一次；
    · cs-test 只输出预测概率，不产生任何评估结论。
""")
    return base_auc


# ─────────────────── 选项 1：特征口径 ───────────────────

def show_feature_spec(df_train):
    """选项1：展示入模特征、缺失分布与被剔除列的理由（口径固化）"""
    _hr("特征口径：入模特征与被剔除列")

    X = build_features(df_train)
    rows = []
    for c in FEATURE_COLS:
        s = X[c]
        kind = '计数' if c in P2.COUNT_COLS else ('连续' if c in P2.CONTINUOUS_COLS else '标志位')
        rows.append({
            '变量': c, '中文名': VAR_CN.get(c, c), '类型': kind,
            '缺失数': int(s.isna().sum()),
            '缺失率': _pct(s.isna().mean(), 3) if s.isna().any() else '—',
            '唯一值': int(s.nunique()),
            '取值范围': f"[{s.min():.4g}, {s.max():.4g}]" if s.notna().any() else '—',
        })
    print(pd.DataFrame(rows).to_string(index=False))

    n_inc = int(df_train['MonthlyIncome'].isna().sum())
    n_dep = int(df_train['NumberOfDependents'].isna().sum())
    print(f"""
  ── 为什么是这 {len(FEATURE_COLS)} 个特征 ──
    · 保留原始缺失（MonthlyIncome / NumberOfDependents 共 {n_inc:,} / {n_dep:,} 条）：
      XGBoost 在分裂时会为缺失值学习一个默认方向，等价于「把缺失当成一个可用的取值」，
      比先填充再入模更贴近数据生成过程（第二部分已证明这两个缺失是 MNAR）。
    · 保留三个结构标志位（{'、'.join(VAR_CN.get(c, c) for c in FLAG_COLS)}）：
      它们记录的是「清洗阶段发生过截断/越界」这一**元信息**，
      在清洗后的取值里已经看不到了（逾期次数一律被截到 96、额度使用率一律被截到 1），
      第三部分 M4 已证明「异常本身」携带增量信息，故必须显式入模。
""")
    print("  ── 明确剔除的列与理由 ──")
    for c, why in EXCLUDED_COLS.items():
        print(f"    · {c:<26} {why}")

    print(f"""
  ── 关于共线性 ──
    三个逾期次数变量之间的 Pearson 相关高达 0.98（由 96/98 极端值造成，Spearman 仅 0.25~0.30）。
    树模型对共线性不敏感（每次只看一个分裂点），故本部分不做变量合并；
    但要注意后果：**SHAP 归因会在共线变量之间分摊贡献**，
    这正是第五部分需要 ALE 做第三方仲裁的原因，不要只看 SHAP 排序下结论。

  ── 关于类别不平衡 ──
    违约率 {_pct(df_train[TARGET].mean(), 3)}（好坏比约
    {int((1 - df_train[TARGET].mean()) / df_train[TARGET].mean())} : 1）。
    本部分**不用** scale_pos_weight / 重采样：AUC、KS 都是排序指标，加权不改变排序；
    而加权会把 PD 系统性抬高，破坏与评分卡的可比性。评估一律用 AUC / KS / Lift，不用准确率。
""")
    return X


# ─────────────────── 选项 2：基线复算 ───────────────────

def show_baseline(card_obj, df_train, df_valid):
    """选项2：由 pkl 复现评分卡 PD/AUC/KS，确认与第三部分记录一致（同口径可比）"""
    _hr("基线复算：评分卡在同一划分上的表现")
    if card_obj is None:
        print("  未找到评分卡对象，跳过。请先运行第三部分选项 8（导出评分卡对象与预测结果）。")
        return None

    res = {}
    rows = []
    for name, df in [('建模训练集', df_train), ('内部测试集', df_valid)]:
        pd_sc, score_sc = scorecard_pd(card_obj, df)
        m = P3._auc_ks(df[TARGET].values, pd_sc)
        res[name] = {'pd': pd_sc, 'score': score_sc, **m}
        rows.append({'数据集': name, '样本数': f"{len(df):,}",
                     'AUC': round(m['auc'], 6), 'Gini': round(m['gini'], 6),
                     'KS': round(m['ks'], 6), '平均PD': _pct(float(np.mean(pd_sc)), 3),
                     '实际违约率': _pct(float(df[TARGET].mean()), 3)})
    print(pd.DataFrame(rows).to_string(index=False))

    rec_auc = float(card_obj['metrics']['valid_auc'])
    rec_ks = float(card_obj['metrics']['valid_ks'])
    got = res['内部测试集']
    ok = abs(got['auc'] - rec_auc) < 1e-6 and abs(got['ks'] - rec_ks) < 1e-6
    print(f"""
  ── 一致性校验 ──
    本次复算：AUC = {got['auc']:.6f}、KS = {got['ks']:.6f}
    pkl 记录：AUC = {rec_auc:.6f}、KS = {rec_ks:.6f}
    结论：{'完全一致 ✓ 说明本部分的评分卡复算与第三部分同口径，双模型差异可直接比较。'
            if ok else '⚠ 不一致，请检查第三部分导出对象与本部分复算口径。'}

  ── 顺带校验秩公式 AUC 与 sklearn 实现等价 ──
    roc_auc_score = {roc_auc_score(df_valid[TARGET], got['pd']):.8f}
    _rank_auc     = {_rank_auc(df_valid[TARGET].values, got['pd']):.8f}
    （两者应在 1e-10 量级内一致，选项 6 的 bootstrap 依赖该等价性。）
""")
    return res


# ─────────────────── 选项 3：超参数搜索 ───────────────────

# ─────────────────── 选项 3：超参数搜索（启发式） ───────────────────
# 相比"固定树数 + 纯随机采样"，这里用了五个具体启发式，每条都对应一个已知缺陷：
#
#   H1 连续减半（successive halving / Hyperband 思路），资源维度 = n_estimators。
#      缺陷：把候选放在**同一个人为设定的固定树数**上比较，该树数未必接近任何候选的最优点；
#      而本数据集的最优点相当靠前（实测峰值在 200 棵附近），固定成大预算就会在"已经过拟合
#      的区间"里给候选排名 —— 实测 300 → 900 棵树时 CV AUC 系统性下降约 0.0030，
#      五个决赛候选全部同向（详见配置区的「为什么树数上限是 300」）。
#      做法：每个候选先给很少的树，按 CV AUC 保留前 1/HPO_FACTOR，树数 ×HPO_FACTOR 再赛一轮；
#      阶梯本身就把"成绩先升后降"暴露出来，晋级决策也落在峰值附近。
#
#   H2 对数均匀采样。
#      缺陷：lr / min_child_weight / reg_lambda / reg_alpha / gamma 本来就该按倍数比较
#      （1,2,4,8…），线性网格会把预算堆在量级偏大的区间、几乎不采样小量级。
#
#   H3 一标准误规则（1-SE rule）。
#      缺陷：CV 均值最高的那个配置常常只是折划分的运气；前几名的真实差距往往小于
#      标准误。信贷模型又偏好简单稳健的设定（易解释、易验证）。
#      做法：在最优均值 1 个标准误范围内，按 (树更浅 → 正则更强 → 学习率更小) 取最保守者。
#
#   H4 多种子复评。
#      缺陷：单次 K 折 CV 的排序噪声常常大于候选之间的真实差距。
#      做法：决赛候选换若干折划分种子重跑，得到可比的 均值±标准误，再交给 H3 判断。
#      注意：只换"折划分"种子、不换模型种子，这样比较的是对划分的稳健性。
#
#   H5 候选池自建。
#      缺陷：纯随机采样可能整池都差，也可能抽到"深树 + 极小叶重"这类几乎注定过拟合的组合。
#      做法：对数均匀采样 + 去重 + 退化组合过滤 + 注入先验配置（warm start）。
PARAM_ORDER = ['max_depth', 'learning_rate', 'subsample', 'colsample_bytree',
               'min_child_weight', 'reg_lambda', 'reg_alpha', 'gamma']

# 先验配置：信贷评分场景的常见稳健区间，作为 warm start 注入候选池（H5）
PRIOR_CONFIGS = [
    dict(max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
         min_child_weight=10.0, reg_lambda=5.0, reg_alpha=0.1, gamma=0.1),
    dict(max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.6,
         min_child_weight=20.0, reg_lambda=10.0, reg_alpha=0.1, gamma=0.5),
    dict(max_depth=6, learning_rate=0.08, subsample=0.9, colsample_bytree=0.8,
         min_child_weight=5.0, reg_lambda=2.0, reg_alpha=0.0, gamma=0.0),
]


def _valid_config(cfg):
    """
    退化组合过滤（H5 的一部分）：把预算从几乎注定过拟合的组合上挪开。

    两条规则来自本数据的常识：正例率只有 6.7%，深树的叶子必须装足够多样本；
    高学习率再配深树，几乎一定在训练集上冲得过快。
    """
    if cfg['max_depth'] >= 8 and cfg['min_child_weight'] < 20:
        return False
    if cfg['learning_rate'] > 0.10 and cfg['max_depth'] > 6:
        return False
    return True


def _build_candidate_pool(n, seed=None):
    """H5 + H2：自建候选池 = 先验配置 + 对数均匀采样（去重、过滤退化组合）"""
    rng = np.random.default_rng(SEED if seed is None else seed)
    pool, seen = [], set()
    for cfg in PRIOR_CONFIGS:                                   # warm start
        item = {k: cfg[k] for k in PARAM_ORDER}
        pool.append(item)
        seen.add(tuple(float(item[k]) for k in PARAM_ORDER))
    guard = 0
    while len(pool) < n and guard < n * 300:
        guard += 1
        raw = {
            'max_depth': float(rng.choice([3, 4, 5, 6, 8])),
            'learning_rate': float(np.exp(rng.uniform(np.log(0.02), np.log(0.15)))),
            'subsample': float(rng.choice([0.7, 0.8, 0.9, 1.0])),
            'colsample_bytree': float(rng.choice([0.5, 0.6, 0.8, 1.0])),
            'min_child_weight': float(np.exp(rng.uniform(np.log(1.0), np.log(40.0)))),
            'reg_lambda': float(np.exp(rng.uniform(np.log(0.5), np.log(30.0)))),
            'reg_alpha': float(np.exp(rng.uniform(np.log(0.01), np.log(5.0)))),
            'gamma': float(np.exp(rng.uniform(np.log(0.01), np.log(2.0)))),
        }
        cfg = {k: (int(round(v)) if k == 'max_depth' else round(v, 4))
               for k, v in raw.items()}
        if not _valid_config(cfg):
            continue
        key = tuple(float(cfg[k]) for k in PARAM_ORDER)
        if key in seen:
            continue
        seen.add(key)
        pool.append(cfg)
    return pool


def _cv_fold_scores(cfg, trees, X, y, fold_seed):
    """一次分层 CV 的逐折 AUC（只变折划分种子，模型种子固定，便于比较划分稳健性）"""
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=fold_seed)
    scores = []
    for tr_i, va_i in skf.split(X, y):
        model = _new_model(n_estimators=trees, n_jobs=N_JOBS, **cfg)
        model.fit(X.iloc[tr_i], y[tr_i], verbose=False)
        scores.append(roc_auc_score(y[va_i], model.predict_proba(X.iloc[va_i])[:, 1]))
    return np.asarray(scores)


def _successive_halving(X, y, pool, verbose=True):
    """
    H1：连续减半搜索。资源 = n_estimators；每轮保留 1/HPO_FACTOR，
    但始终不少于 HPO_TOP_K 个，保证决赛圈有足够候选供 H3 的一标准误规则挑选。
    """
    alive = list(range(len(pool)))
    trees = HPO_MIN_RESOURCES
    rows, rnd = [], 0
    while True:
        rnd += 1
        scored = []
        for i in alive:
            s = _cv_fold_scores(pool[i], trees, X, y, SEED)
            rec = {'轮次': rnd, '候选': i + 1, '树数': trees,
                   'CV_AUC均值': float(s.mean()),
                   'CV_AUC标准误': float(s.std(ddof=1) / np.sqrt(len(s))),
                   '本轮训练树数': trees * CV_FOLDS}
            rec.update(pool[i])
            rows.append(rec)
            scored.append((float(s.mean()), i))
        scored.sort(key=lambda t: -t[0])
        at_max = trees >= HPO_MAX_RESOURCES
        n_keep = HPO_TOP_K if at_max else max(HPO_TOP_K, len(alive) // HPO_FACTOR)
        n_keep = max(1, min(n_keep, len(alive)))
        if verbose:
            print(f"    第 {rnd} 轮：{len(alive):>2} 个候选 × {trees:>4} 棵树 × {CV_FOLDS} 折"
                  f"  →  保留 {n_keep} 个（本轮最优 CV AUC = {scored[0][0]:.5f}）")
        alive = [i for _, i in scored[:n_keep]]
        if at_max or len(alive) <= 1:
            break
        trees = min(trees * HPO_FACTOR, HPO_MAX_RESOURCES)
    return pd.DataFrame(rows), alive


def _rescore_multiseed(X, y, pool, cands, verbose=True):
    """H4：决赛候选多种子复评 —— 换折划分得到可比的 均值±标准误"""
    rows = []
    for i in cands:
        parts = [_cv_fold_scores(pool[i], HPO_REPEAT_TREES, X, y, SEED)]
        for extra in range(HPO_REPEAT_SEEDS):
            parts.append(_cv_fold_scores(pool[i], HPO_REPEAT_TREES, X, y,
                                         SEED + 1000 * (extra + 1)))
        s = np.concatenate(parts)
        rec = {'候选': i + 1, '复评均值': float(s.mean()),
               '复评标准误': float(s.std(ddof=1) / np.sqrt(len(s))),
               '复评折数': int(len(s)), '复评树数': HPO_REPEAT_TREES}
        rec.update(pool[i])
        rows.append(rec)
        if verbose:
            print(f"    候选 {i + 1:>2}：复评均值 {s.mean():.5f} ± {rec['复评标准误']:.5f}"
                  f"（{len(s)} 折）")
    df = pd.DataFrame(rows)
    return df, {int(r['候选']): r for _, r in df.iterrows()}


def _one_se_pick(rs_df):
    """
    H3：一标准误规则。返回 (选中的候选号, 阈值, 复评最优候选号)。

    在均值不低于 (最优均值 − 1 个标准误) 的候选里，取最保守的一个：
    树更浅 → 正则更强（reg_lambda 大）→ 学习率更小。
    """
    best = rs_df.loc[rs_df['复评均值'].idxmax()]
    thr = float(best['复评均值']) - (float(best['复评标准误']) if HPO_ONE_SE else 0.0)
    near = rs_df[rs_df['复评均值'] >= thr].sort_values(
        ['max_depth', 'reg_lambda', 'learning_rate'], ascending=[True, False, True])
    return int(near.iloc[0]['候选']), thr, int(best['候选'])


def tune_hyperparams(df_train, base_auc=None):
    """
    选项3：超参数搜索（默认启发式引擎；HPO_ENGINE='random' 可切回旧的随机搜索）

    全部候选的评估都只在建模训练集内部进行，内部测试集不参与。
    """
    _hr("超参数搜索（启发式：连续减半 + 多种子复评 + 一标准误规则）")
    if HPO_ENGINE == 'random':
        return _tune_random(df_train, base_auc)

    X, y = build_features(df_train), df_train[TARGET].astype(int).values
    pool = _build_candidate_pool(SEARCH_N_ITER)
    n_prior = sum(1 for c in pool if c in PRIOR_CONFIGS)
    ladder = [HPO_MIN_RESOURCES]
    while ladder[-1] < HPO_MAX_RESOURCES:
        ladder.append(min(ladder[-1] * HPO_FACTOR, HPO_MAX_RESOURCES))
    print(f"  引擎：启发式（H1 连续减半 / H2 对数均匀 / H3 一标准误 / H4 多种子复评 / H5 候选池自建）")
    print(f"  候选池：{len(pool)} 个（含 {n_prior} 个先验配置）；资源阶梯（树数）：{ladder}")
    print(f"  淘汰规则：每轮保留 1/{HPO_FACTOR}，但不低于 {HPO_TOP_K} 个；"
          f"决赛 {HPO_TOP_K} 个候选再用 {HPO_REPEAT_SEEDS + 1} 组折划分 × {HPO_REPEAT_TREES} 棵树复评")
    print(f"  一标准误规则：{'开启（1SE 内选最保守配置）' if HPO_ONE_SE else '关闭（直接取均值最优）'}")
    print(f"  评分口径：roc_auc × {CV_FOLDS} 折分层 CV；fold seed = {SEED}；仅用训练集")

    t0 = time.time()
    halving, finalists = _successive_halving(X, y, pool)
    print("\n  ── 复评阶段（H4）──")
    rescore, rs_map = _rescore_multiseed(X, y, pool, finalists)

    picked_id, thr, best_id = _one_se_pick(rescore)
    picked = pool[picked_id - 1]
    best_row = rs_map[picked_id]
    cv_auc = float(best_row['复评均值'])
    cv_std = float(best_row['复评标准误'])
    elapsed = time.time() - t0

    budget = int(halving['本轮训练树数'].sum()
                 + len(rescore) * rescore['复评折数'].iloc[0] * HPO_REPEAT_TREES)
    print(f"""
  ── 选择结果 ──
    · 复评均值最优：候选 {best_id}（{rs_map[best_id]['复评均值']:.5f}）
    · 一标准误阈值：{thr:.5f}；阈值内的候选 {int((rescore['复评均值'] >= thr).sum())} 个
    · 最终选中：候选 {picked_id}（{'即复评最优' if picked_id == best_id else '1SE 内更保守者'}）
      {picked}
    · 复评得分：{cv_auc:.5f} ± {cv_std:.5f}（{int(best_row['复评折数'])} 折）
    · 本次搜索共训练约 {budget:,} 棵树，用时 {elapsed / 60:.1f} 分钟
""")
    if picked_id != best_id:
        b = rs_map[best_id]
        print(f"  ── 为什么没选复评最优的那个 ──\n"
              f"    候选 {best_id} 均值 {b['复评均值']:.5f}、候选 {picked_id} 均值 "
              f"{cv_auc:.5f}，差距 {b['复评均值'] - cv_auc:.5f} 小于 1 个标准误 "
              f"（{b['复评标准误']:.5f}），统计上分不出高下；\n"
              f"    于是按「简单优先」取更浅的树 / 更强的正则：max_depth "
              f"{int(b['max_depth'])} → {int(picked['max_depth'])}，reg_lambda "
              f"{b['reg_lambda']:.3f} → {picked['reg_lambda']:.3f}。\n")

    show = halving.sort_values(['轮次', 'CV_AUC均值'], ascending=[True, False]).reset_index(drop=True)
    rescore_show = rescore.copy()
    rescore_show['是否选中'] = (rescore_show['候选'] == picked_id).map({True: '★ 最终选中', False: ''})
    rescore_show = rescore_show.sort_values('复评均值', ascending=False).reset_index(drop=True)
    _save_table(show, 'table_xgb_tuning.csv')
    _save_table(rescore_show, 'table_xgb_tuning_rescore.csv')

    # ── 可视化：预算阶梯 + 决赛复评 ──
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))
    ax = axes[0]
    survivors = show[show['候选'].isin(show[show['轮次'] > 1]['候选'].unique())]
    dead = show[~show['候选'].isin(survivors['候选'].unique())]
    ax.scatter(dead['树数'], dead['CV_AUC均值'], s=18, color='lightgray', edgecolor='gray',
               zorder=1, label='第 1 轮即被淘汰')
    for cid, grp in survivors.groupby('候选'):
        grp = grp.sort_values('树数')
        ax.plot(grp['树数'], grp['CV_AUC均值'], '-o', markersize=5, linewidth=1.6,
                alpha=0.85, zorder=3, label=f"候选{cid}")
    if base_auc is not None and base_auc == base_auc:
        ax.axhline(base_auc, color='coral', linestyle='--', linewidth=1.8,
                   label=f'评分卡基线 {base_auc:.5f}')
    ax.set_xscale('log')
    ax.set_xlabel('树数（对数刻度 = 该候选获得的预算）')
    ax.set_ylabel('CV AUC（%d 折分层）' % CV_FOLDS)
    ax.set_title('H1 连续减半：候选成绩随预算上升（灰点 = 首轮淘汰）', fontsize=12)
    ax.grid(True, alpha=0.3)
    if len(survivors['候选'].unique()) <= 12:
        ax.legend(fontsize=7, ncol=2)

    ax = axes[1]
    r = rescore_show.sort_values('复评均值')
    ypos = np.arange(len(r))
    colors = ['coral' if v == '★ 最终选中' else 'steelblue' for v in r['是否选中']]
    ax.barh(ypos, r['复评均值'], xerr=r['复评标准误'], color=colors, alpha=0.85,
            edgecolor='black', error_kw={'linewidth': 1.2})
    ax.axvline(thr, color='green', linestyle='--', linewidth=1.6,
               label=f'1SE 阈值 {thr:.5f}')
    ax.axvline(float(r['复评均值'].max()), color='gray', linestyle=':', linewidth=1.4,
               label=f'复评最优 {r["复评均值"].max():.5f}')
    for yi, (_, row) in zip(ypos, r.iterrows()):
        ax.text(row['复评均值'], yi + 0.22,
                f"{row['复评均值']:.5f}±{row['复评标准误']:.5f}  "
                f"d={int(row['max_depth'])} λ={row['reg_lambda']:.2f}",
                ha='center', fontsize=8)
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"候选{int(c)}" for c in r['候选']], fontsize=9)
    ax.set_xlabel('多种子复评均值 AUC（误差棒 = 标准误）')
    ax.set_title('H4 决赛复评 + H3 一标准误规则', fontsize=12)
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(True, alpha=0.3, axis='x')
    lo = float((r['复评均值'] - r['复评标准误']).min())
    hi = float((r['复评均值'] + r['复评标准误']).max())
    pad = max((hi - lo) * 0.35, 0.0008)
    ax.set_xlim(lo - pad, hi + pad * 1.6)
    plt.suptitle('启发式超参数搜索：连续减半 → 多种子复评 → 一标准误选择', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _finish_figure(fig, f'{FIG_PREFIX}fig01_tuning_cv.png')

    return {'best_params': {k: (int(v) if k == 'max_depth' else float(v))
                            for k, v in picked.items()},
            'cv_auc': cv_auc, 'cv_std': cv_std, 'engine': 'heuristic',
            'halving': show, 'rescore': rescore_show, 'cv_results': show,
            'picked_id': picked_id, 'best_id': best_id, 'one_se_threshold': thr,
            'budget_trees': budget, 'elapsed': elapsed, 'search': None,
            'resource_ladder': ladder, 'candidate_pool': pool}


def _tune_random(df_train, base_auc=None):
    """
    选项3（旧引擎，保留用于对照与复现）：RandomizedSearchCV + 分层 K 折（**只用训练集**）

    搜索阶段固定 N_ESTIMATORS 且不早停：早停需要每个折各自的 eval_set，
    在 CV 内部做会让各候选配置的"有效树数"不可比，污染超参数比较。
    早停留给选项 4 的最终拟合。
    """
    _hr("超参数搜索（RandomizedSearchCV + 分层 K 折）")
    X = build_features(df_train)
    y = df_train[TARGET].astype(int).values
    print(f"  搜索空间：{SEARCH_N_ITER} 个随机配置 × {CV_FOLDS} 折 = "
          f"{SEARCH_N_ITER * CV_FOLDS} 次拟合；树数固定 {N_ESTIMATORS}、early_stopping 关闭")
    print(f"  评分指标：roc_auc（与第三部分 AUC 同口径）；seed = {SEED}")
    print("  说明：搜索只在建模训练集内部进行，内部测试集不参与。")

    base = _new_model(n_jobs=1 if N_JOBS == -1 else N_JOBS)  # 折间并行，单模型内不再并行
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(base, PARAM_DIST, n_iter=SEARCH_N_ITER, scoring='roc_auc',
                                cv=cv, random_state=SEED, n_jobs=N_JOBS, refit=True, verbose=0)
    t0 = time.time()
    search.fit(X, y)
    elapsed = time.time() - t0

    res_all = pd.DataFrame(search.cv_results_).sort_values('rank_test_score').reset_index(drop=True)
    show = res_all[['rank_test_score', 'mean_test_score', 'std_test_score', 'mean_fit_time']].copy()
    show['mean_test_score'] = show['mean_test_score'].round(5)
    show['std_test_score'] = show['std_test_score'].round(5)
    show['mean_fit_time'] = show['mean_fit_time'].round(2)
    show['params'] = res_all['params'].apply(
        lambda d: ', '.join(f'{k}={v}' for k, v in sorted(d.items())))
    print(f"\n  搜索完成，用时 {elapsed / 60:.1f} 分钟。CV 结果（按 CV AUC 降序，前 10）：")
    print(show.head(10).to_string(index=False))

    best = {k: (int(v) if isinstance(v, (int, np.integer)) else float(v))
            for k, v in search.best_params_.items()}
    best_std = float(res_all.loc[res_all['rank_test_score'] == 1, 'std_test_score'].iloc[0])
    print(f"""
  ── 最优配置 ──
    {best}
    CV AUC = {search.best_score_:.5f}（折间标准差 {best_std:.5f}）

  ── 解读提示 ──
    · CV AUC 与最终内部测试集 AUC 通常同量级；若测试集明显更低，说明搜索过拟合了 CV 折，
      此时应缩小搜索空间或减少候选配置，而不是继续加 n_iter；
    · 搜索阶段的天花板往往由 learning_rate × n_estimators 的预算决定：
      本次固定 {N_ESTIMATORS} 棵树，最优学习率若落在搜索区间下端（0.02），
      说明还能靠"更小学习率 + 更多树"再挤一点，代价是训练时间线性上升。
""")

    _save_table(show, 'table_xgb_tuning.csv')

    # ── 可视化：候选配置的 CV AUC 分布（取前 top_n，误差棒为折间标准差）──
    top_n = min(15, len(res_all))
    top = res_all.head(top_n).iloc[::-1].reset_index(drop=True)
    labels = []
    for _, r in top.iterrows():
        p = r['params']
        labels.append(f"#{int(r['rank_test_score'])}  "
                      f"depth={p['max_depth']}, lr={p['learning_rate']}, "
                      f"mcw={p['min_child_weight']}")
    fig, ax = plt.subplots(figsize=(10.5, max(4.5, 0.44 * top_n)))
    ax.barh(labels, top['mean_test_score'], xerr=top['std_test_score'],
            color='steelblue', alpha=0.85, edgecolor='black', error_kw={'linewidth': 1.2})
    for i, v in enumerate(top['mean_test_score']):
        ax.text(v, i + 0.28, f'{v:.5f}', ha='center', fontsize=8)
    if base_auc is not None and base_auc == base_auc:
        ax.axvline(base_auc, color='coral', linestyle='--', linewidth=1.8,
                   label=f'评分卡基线 AUC = {base_auc:.5f}')
        ax.legend(fontsize=9, loc='lower right')
    ax.set_xlabel(f'CV AUC（分层 {CV_FOLDS} 折，仅训练集）')
    ax.set_title(f'XGBoost 超参数搜索：前 {top_n} 个配置（误差棒 = 折间标准差）', fontsize=12)
    ax.grid(True, alpha=0.3, axis='x')
    lo = float(top['mean_test_score'].min() - top['std_test_score'].max() - 0.001)
    hi = float(top['mean_test_score'].max() + top['std_test_score'].max() + 0.001)
    ax.set_xlim(lo, hi)
    plt.tight_layout()
    _finish_figure(fig, f'{FIG_PREFIX}fig01_tuning_cv.png')

    return {'best_params': best, 'cv_auc': float(search.best_score_),
            'cv_std': best_std, 'search': search, 'cv_results': show, 'elapsed': elapsed}


# ─────────────────── 选项 4：最终拟合 ───────────────────

def fit_final_model(df_train, best_params, tuning_info=None):
    """
    选项4：用最优配置在训练集上拟合最终模型

    与搜索阶段的差别：
      · 打开早停，用**嵌套验证集**监控（不是内部测试集）；
      · 单次拟合，记录 best_iteration；随后用该树数在全部训练样本上重训一次。
    """
    _hr("最终模型拟合（嵌套验证集早停 + isotonic 校准）")
    if not best_params:
        print("  ⚠ 尚无最优参数，请先运行选项 3。")
        return None

    sub_tr, sub_va = _nested_split(df_train, verbose=True)
    X_tr, y_tr = build_features(sub_tr), sub_tr[TARGET].astype(int).values
    X_va, y_va = build_features(sub_va), sub_va[TARGET].astype(int).values

    params = dict(best_params)
    params['n_estimators'] = max(N_ESTIMATORS, 2000)      # 给足上限，由早停决定实际树数
    params['early_stopping_rounds'] = EARLY_STOPPING_ROUNDS
    model = _new_model(**params)
    print(f"  参数：{params}")
    print(f"  早停：{EARLY_STOPPING_ROUNDS} 轮无提升即停；树数上限 {params['n_estimators']}")

    t0 = time.time()
    model.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_va, y_va)], verbose=False)
    elapsed = time.time() - t0
    best_it = int(getattr(model, 'best_iteration', -1))
    hist = model.evals_result()
    curve = pd.DataFrame({'迭代': np.arange(len(hist['validation_1']['auc'])) + 1,
                          '拟合集AUC': hist['validation_0']['auc'],
                          '嵌套验证集AUC': hist['validation_1']['auc']})
    n_used = (best_it + 1) if best_it >= 0 else int(params['n_estimators'])
    print(f"""
  ── 拟合结果 ──
    · 用时 {elapsed:.1f} 秒；实际使用树数 = {n_used}（上限 {params['n_estimators']}，早停生效）
    · 嵌套验证集最优 AUC = {curve['嵌套验证集AUC'].max():.5f}
    · 拟合集最优 AUC = {curve['拟合集AUC'].max():.5f}
      （两者差距 {curve['拟合集AUC'].max() - curve['嵌套验证集AUC'].max():+.5f}，就是过拟合程度）

  ── 关于树数的纪律 ──
    早停用的是训练集内部切出的嵌套验证集，**没有**碰内部测试集。
    若改用内部测试集做早停，测试集就被"看过"了，选项 5 的一次性评估随即失效。
""")

    # ── isotonic 校准（同一嵌套验证集，避免二次泄漏）──
    p_va_raw = model.predict_proba(X_va)[:, 1]
    iso = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0)
    iso.fit(p_va_raw, y_va)
    p_va_cal = iso.predict(p_va_raw)
    brier_raw = float(np.mean((p_va_raw - y_va) ** 2))
    brier_cal = float(np.mean((p_va_cal - y_va) ** 2))
    print("  ── PD 校准（isotonic，拟合于嵌套验证集）──")
    print(f"    Brier 分数：原始 {brier_raw:.6f} → 校准后 {brier_cal:.6f}"
          f"（{'改善' if brier_cal < brier_raw else '未改善，可直接使用原始 PD'}）")
    print(f"    校准后 PD 均值 {p_va_cal.mean():.4%}"
          f"（嵌套验证集实际违约率 {y_va.mean():.4%}）")

    # ── KS 阈值（也在嵌套验证集上选）──
    cut_pd = _ks_cutoff(y_va, p_va_cal)
    print(f"    决策阈值（嵌套验证集 KS 最大点）：PD = {cut_pd:.6f}"
          f"（对应拒绝率 {_pct(float((p_va_cal >= cut_pd).mean()), 2)}）")

    # ── 用早停确定的树数在全部训练样本上重训最终模型 ──
    final_params = dict(best_params)
    final_params['n_estimators'] = n_used
    X_all, y_all = build_features(df_train), df_train[TARGET].astype(int).values
    final_model = _new_model(**final_params)
    t0 = time.time()
    final_model.fit(X_all, y_all, verbose=False)
    print(f"\n  已在全部 {len(df_train):,} 条训练样本上重训最终模型"
          f"（{n_used} 棵树，用时 {time.time() - t0:.1f} 秒）")
    print("  说明：树数由嵌套子集上的早停确定，最终模型用满训练集重训一次，"
          "既避免浪费 15% 样本，也不引入任何测试集信息。")

    # 训练阶段串行（可复现），训练完成后放开推理线程（只提速、不改数值）：
    # 这个对象会被 pkl 固化并交给第五部分做 SHAP —— 不改的话 SHAP 会跟着单线程跑，慢 15 倍。
    _release_inference_threads(final_model)

    return {'model': final_model, 'params': final_params, 'n_trees': n_used,
            'calibrator': iso, 'cutoff_pd': cut_pd, 'curve': curve,
            'brier_raw': brier_raw, 'brier_cal': brier_cal,
            'nested_valid': sub_va, 'fit_seconds': elapsed,
            'nested_auc': float(curve['嵌套验证集AUC'].max()),
            'tuning_info': tuning_info}


# ─────────────────── 选项 5：一次性评估 ───────────────────

def evaluate_model(fit_res, card_obj, df_train, df_valid):
    """
    选项5：在内部测试集上做**一次性**评估

    报告：AUC / Gini / KS、KS 阈值下的混淆矩阵与 Lift、风险十分位、
          PD 校准（原始 vs isotonic）、PD 分布 PSI（训练集 vs 内部测试集）。
    """
    _hr("内部测试集一次性评估")
    if fit_res is None:
        print("  ⚠ 尚未拟合模型，请先运行选项 4。")
        return None
    model, iso = fit_res['model'], fit_res['calibrator']

    X_tr, X_va = build_features(df_train), build_features(df_valid)
    y_tr, y_va = df_train[TARGET].values, df_valid[TARGET].values
    p_tr_raw, p_va_raw = model.predict_proba(X_tr)[:, 1], model.predict_proba(X_va)[:, 1]
    p_tr, p_va = iso.predict(p_tr_raw), iso.predict(p_va_raw)

    m_tr, m_va = P3._auc_ks(y_tr, p_tr), P3._auc_ks(y_va, p_va)
    metrics = pd.DataFrame([
        {'数据集': '建模训练集', '样本数': f"{len(p_tr):,}", '违约数': m_tr['n_bad'],
         'AUC': round(m_tr['auc'], 6), 'Gini': round(m_tr['gini'], 6),
         'KS': round(m_tr['ks'], 6), 'KS阈值PD': round(m_tr['cutoff_pd'], 6),
         '平均PD': _pct(float(p_tr.mean()), 3), '实际违约率': _pct(float(y_tr.mean()), 3)},
        {'数据集': '内部测试集', '样本数': f"{len(p_va):,}", '违约数': m_va['n_bad'],
         'AUC': round(m_va['auc'], 6), 'Gini': round(m_va['gini'], 6),
         'KS': round(m_va['ks'], 6), 'KS阈值PD': round(m_va['cutoff_pd'], 6),
         '平均PD': _pct(float(p_va.mean()), 3), '实际违约率': _pct(float(y_va.mean()), 3)},
    ])
    print(metrics.to_string(index=False))

    base_auc = float(card_obj['metrics']['valid_auc']) if card_obj is not None else np.nan
    base_ks = float(card_obj['metrics']['valid_ks']) if card_obj is not None else np.nan
    print(f"""
  ── 判别力解读（行业经验标准）──
    KS  < 0.20 弱；0.20~0.40 可接受；0.40~0.60 良好；> 0.60 优秀
    AUC 0.5 无区分；0.6~0.7 一般；0.7~0.8 良好；> 0.8 优秀

    内部测试集：XGBoost AUC = {m_va['auc']:.5f}、KS = {m_va['ks']:.5f}
    {f'对比评分卡：ΔAUC = {m_va["auc"] - base_auc:+.5f}、ΔKS = {m_va["ks"] - base_ks:+.5f}'
      if base_auc == base_auc else ''}
    泛化差距（训练集 − 内部测试集）：ΔAUC = {m_tr['auc'] - m_va['auc']:+.5f}、
    ΔKS = {m_tr['ks'] - m_va['ks']:+.5f}
    {'（差距较大，提示过拟合：应减小 max_depth 或提高 reg_lambda）'
      if (m_tr['auc'] - m_va['auc']) > 0.01 else '（差距很小，未见明显过拟合）'}
""")

    # ── KS 阈值下的混淆矩阵（阈值来自嵌套验证集，不来自内部测试集）──
    cut = fit_res['cutoff_pd']
    cm_rows = []
    for name, y, p in [('建模训练集', y_tr, p_tr), ('内部测试集', y_va, p_va)]:
        rej = p >= cut
        n_rej = int(rej.sum())
        tn, fp, fn, tp = confusion_matrix(y, rej.astype(int), labels=[0, 1]).ravel()
        cm_rows.append({
            '数据集': name, 'PD阈值': round(cut, 6), '拒绝率': _pct(float(rej.mean()), 2),
            '拒绝组违约率': _pct(float(y[rej].mean()), 3) if n_rej else '—',
            '通过组违约率': _pct(float(y[~rej].mean()), 3),
            '坏客户捕获率(召回)': _pct(float(y[rej].sum() / y.sum()), 2),
            '拒绝组精确率': _pct(float(y[rej].mean()), 2) if n_rej else '—',
            '误拒好客户数': int(fp), '漏放坏客户数': int(fn),
            '提升度': round(float(y[rej].mean() / y.mean()), 3) if n_rej else np.nan,
        })
    cut_df = pd.DataFrame(cm_rows)
    print(cut_df.to_string(index=False))
    print(f"""
  ── 阈值来源说明 ──
    拒绝线 PD = {cut:.6f} 取自**嵌套验证集**（训练集内部）的 KS 最大点，再原样应用到内部测试集 ——
    与第三部分"阈值只从训练侧产生"的约定一致。
    注意 XGBoost 的样本内 KS 明显高于样本外，故不能用拟合集自身的 KS 最大点选阈值
    （这一点与评分卡不同：评分卡参数量极小，样本内外差距可以忽略）。
""")

    # ── 风险十分位（复用第三部分实现，保证口径一致）──
    dec = P3._risk_decile_table(y_va, p_va, p_va).drop(columns=['平均分数'])
    print("\n  风险十分位表（内部测试集）：")
    print(dec.to_string(index=False))

    # ── PD 校准检查 ──
    cal = dec[['风险分层', '平均预测PD', '实际违约率', '样本数']].copy()
    cal['偏差(实际-预测)'] = (cal['实际违约率'] - cal['平均预测PD']).round(6)
    print("\n  PD 校准（校准后）：")
    print(cal.to_string(index=False))
    mean_pd, actual = float(p_va.mean()), float(y_va.mean())
    raw_bias = float(p_va_raw.mean()) - actual
    print(f"""
  ── 校准结论 ──
    · 内部测试集平均预测 PD = {mean_pd:.4%}，实际违约率 = {actual:.4%}，
      整体偏差 {mean_pd - actual:+.4%}
      → {'校准良好' if abs(mean_pd - actual) < 0.005 else '存在系统性偏差，第八部分融合前需重估截距'}；
    · 校准前（原始 PD）整体偏差 {raw_bias:+.4%}，
      isotonic 校准{'明显改善了整体水平' if abs(mean_pd - actual) < abs(raw_bias) else '未改善整体水平，仅修正了局部单调性'}。

  ── PD 稳定性（PSI）──
    训练集 vs 内部测试集 PD 分布 PSI（复用第二部分 compute_psi，等频分箱）：
    {_psi_str(p_tr, p_va)}
    判定标准：< 0.1 稳定；0.1~0.25 轻微偏移；≥ 0.25 显著偏移。
    XGBoost 比评分卡更容易在分布外样本上外推，上线前必须按月复算这一指标。
""")

    # ── 落盘 ──
    _save_table(metrics, 'table_xgb_metrics.csv')
    _save_table(cut_df, 'table_xgb_cutoff.csv')
    _save_table(dec, 'table_xgb_deciles.csv')
    _save_table(cal, 'table_xgb_calibration.csv')
    psi_val, psi_detail = P2.compute_psi(pd.Series(p_tr), pd.Series(p_va))
    _save_table(psi_detail, 'table_xgb_psi_detail.csv')

    # ── 可视化 1：ROC + KS 曲线（同图并画评分卡，直接可比）──
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    ax = axes[0]
    fpr, tpr, _ = roc_curve(y_va, p_va)
    ax.plot(fpr, tpr, color='coral', linewidth=2.4, label=f'XGBoost  AUC = {m_va["auc"]:.5f}')
    if card_obj is not None:
        pd_sc, _ = scorecard_pd(card_obj, df_valid)
        fpr2, tpr2, _ = roc_curve(y_va, pd_sc)
        ax.plot(fpr2, tpr2, color='steelblue', linewidth=2.0, linestyle='--',
                label=f'评分卡基线  AUC = {base_auc:.5f}')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='随机猜测')
    ax.set_xlabel('假正率 FPR')
    ax.set_ylabel('真正率 TPR')
    ax.set_title('ROC 曲线（内部测试集）', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    d = pd.DataFrame({'y': y_va, 'p': p_va}).sort_values('p', ascending=False).reset_index(drop=True)
    xs = np.arange(1, len(d) + 1) / len(d)
    cum_bad = d['y'].cumsum() / d['y'].sum() * 100
    cum_good = (1 - d['y']).cumsum() / (1 - d['y']).sum() * 100
    ax.plot(xs, cum_bad, color='coral', linewidth=2.2, label='坏客户累计占比')
    ax.plot(xs, cum_good, color='steelblue', linewidth=1.8, label='好客户累计占比')
    ks_i = int((cum_bad - cum_good).abs().idxmax())
    ax.annotate(f'KS = {m_va["ks"]:.5f}', xy=(xs[ks_i], 50),
                xytext=(max(xs[ks_i] * 0.35, 0.05), 62),
                arrowprops=dict(arrowstyle='->', color='black'), fontsize=10)
    ax.set_xlabel('按 PD 降序的样本累计占比')
    ax.set_ylabel('累计占比 (%)')
    ax.set_title('KS 曲线（内部测试集）', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.suptitle('XGBoost 判别力：ROC 与 KS（与评分卡对照）', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _finish_figure(fig, f'{FIG_PREFIX}fig02_roc_ks.png')

    # ── 可视化 2：十分位 Lift + 校准 + 累计捕获 ──
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    ax = axes[0]
    x = np.arange(len(dec))
    ax.bar(x, dec['实际违约率'] * 100, color='coral', alpha=0.85, edgecolor='black',
           label='实际违约率(%)')
    ax.plot(x, dec['平均预测PD'] * 100, 'o-', color='steelblue', linewidth=2, markersize=6,
            label='平均预测PD(%)')
    ax.axhline(float(y_va.mean()) * 100, color='gray', linestyle='--', linewidth=1.2,
               label=f'整体违约率 {float(y_va.mean()) * 100:.2f}%')
    ax.set_xticks(x)
    ax.set_xticklabels([s.split('(')[0] for s in dec['风险分层']], fontsize=9)
    ax.set_ylabel('违约率 (%)')
    ax.set_title('风险十分位：预测 PD vs 实际违约率', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    ax = axes[1]
    ax2 = ax.twinx()
    ax.bar(x - 0.2, dec['样本数'], 0.4, color='steelblue', alpha=0.8, edgecolor='black',
           label='样本数')
    ax.set_ylabel('样本数', color='steelblue')
    ax2.plot(x + 0.2, dec['累计违约捕获率'] * 100, 'o-', color='coral', linewidth=2.2,
             markersize=7, label='累计违约捕获率(%)')
    ax2.set_ylabel('累计违约捕获率 (%)', color='coral')
    for xi, v in zip(x + 0.2, dec['累计违约捕获率'] * 100):
        ax2.text(xi, v + 2, f'{v:.1f}%', ha='center', fontsize=8, color='#993C1D')
    ax.set_xticks(x)
    ax.set_xticklabels([s.split('(')[0] for s in dec['风险分层']], fontsize=9)
    ax.set_title('十分位样本量与累计违约捕获率', fontsize=12)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9, loc='upper left')
    ax.grid(True, alpha=0.3, axis='y')
    plt.suptitle('XGBoost 风险分层与校准（内部测试集）', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _finish_figure(fig, f'{FIG_PREFIX}fig03_decile_calibration.png')

    # ── 可视化 3：PD 分布 + PSI 分箱 ──
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    ax = axes[0]
    hi = max(float(np.percentile(p_tr, 99.5)), float(np.percentile(p_va, 99.5)))
    bins = np.linspace(0, hi if hi > 0 else 1.0, 40)
    ax.hist(p_tr, bins=bins, density=True, alpha=0.6, color='steelblue', label='建模训练集')
    ax.hist(p_va, bins=bins, density=True, alpha=0.6, color='coral', label='内部测试集')
    ax.set_xlabel('预测 PD')
    ax.set_ylabel('密度')
    ax.set_title('PD 分布对比', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    psi_col = 'PSI' if 'PSI' in psi_detail.columns else psi_detail.columns[-1]
    ax.bar(np.arange(len(psi_detail)), psi_detail[psi_col], color='steelblue', alpha=0.85,
           edgecolor='black')
    ax.axhline(0.1, color='orange', linestyle='--', linewidth=1.5, label='0.1 需关注')
    ax.axhline(0.25, color='red', linestyle='--', linewidth=1.5, label='0.25 显著偏移')
    ax.set_title(f'PD 分布 PSI 分箱明细（合计 {psi_val:.5f}）', fontsize=12)
    ax.set_xlabel('分箱序号')
    ax.set_ylabel('PSI 贡献')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    plt.suptitle('PD 稳定性检查（训练集 vs 内部测试集）', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _finish_figure(fig, f'{FIG_PREFIX}fig04_pd_psi.png')

    return {'pd_train': p_tr, 'pd_valid': p_va, 'pd_train_raw': p_tr_raw,
            'pd_valid_raw': p_va_raw, 'metrics': metrics, 'm_train': m_tr, 'm_valid': m_va,
            'cutoff': cut_df, 'deciles': dec, 'calibration': cal,
            'psi': float(psi_val), 'psi_detail': psi_detail,
            'mean_pd': mean_pd, 'actual': actual}


# ─────────────────── 选项 6：双模型对比 ───────────────────

def compare_models(fit_res, eval_res, card_obj, df_train, df_valid):
    """
    选项6：与评分卡的对比 —— 差距有多大、是否显著、差在哪些样本上

    配对 bootstrap：同一批重抽样索引下同时算两个模型的 AUC，再取差值分布。
    这利用了"两个模型面对同一批样本"的配对结构，比各自独立估 AUC 再相减更有效。
    """
    _hr("双模型对比：判别力差距与显著性")
    if fit_res is None or eval_res is None:
        print("  ⚠ 需要先完成选项 4 与选项 5。")
        return None
    if card_obj is None:
        print("  ⚠ 未找到评分卡对象，无法做双模型对比（请先运行第三部分选项 8）。")
        return None

    y = df_valid[TARGET].values
    p_xgb = eval_res['pd_valid']
    p_sc, score_sc = scorecard_pd(card_obj, df_valid)

    auc_xgb, auc_sc = _rank_auc(y, p_xgb), _rank_auc(y, p_sc)
    d_auc, d_ks = auc_xgb - auc_sc, _ks(y, p_xgb) - _ks(y, p_sc)
    print(f"  内部测试集（{len(y):,} 条）点估计：")
    print(f"    AUC：XGBoost {auc_xgb:.5f}  vs  评分卡 {auc_sc:.5f}  →  Δ = {d_auc:+.5f}")
    print(f"    KS ：XGBoost {_ks(y, p_xgb):.5f}  vs  评分卡 {_ks(y, p_sc):.5f}"
          f"  →  Δ = {d_ks:+.5f}")

    rng = np.random.default_rng(SEED)
    n = len(y)
    boot_auc, boot_ks = [], []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        boot_auc.append(_rank_auc(yy, p_xgb[idx]) - _rank_auc(yy, p_sc[idx]))
        boot_ks.append(_ks(yy, p_xgb[idx]) - _ks(yy, p_sc[idx]))
    boot_auc, boot_ks = np.asarray(boot_auc), np.asarray(boot_ks)
    ci_auc = np.percentile(boot_auc, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    ci_ks = np.percentile(boot_ks, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    p_sign = float(np.mean(boot_auc <= 0))
    sig = bool(ci_auc[0] > 0)
    print(f"""
  ── 配对 bootstrap（{len(boot_auc)} 次有效重抽，seed = {SEED}）──
    ΔAUC = {d_auc:+.5f}   95%CI [{ci_auc[0]:+.5f}, {ci_auc[1]:+.5f}]
    ΔKS  = {d_ks:+.5f}   95%CI [{ci_ks[0]:+.5f}, {ci_ks[1]:+.5f}]
    bootstrap 中 ΔAUC ≤ 0 的比例 = {p_sign:.4f}
    → 结论：{'提升统计显著（置信区间不跨 0），复杂模型的判别力提升是真实的'
              if sig else '提升不显著（置信区间跨 0），在当前数据上引入复杂模型缺乏判别力上的理由'}

  ── 该怎么解读这个结论 ──
    · 内部测试集只有 {len(y):,} 条、违约 {int(y.sum()):,} 条，ΔAUC 的抽样误差本身就在 ±0.005 量级，
      因此"小数点后第四位的领先"没有意义，必须看置信区间；
    · 若提升不显著：应把评分卡作为主模型，XGBoost 退为"发现非线性与交互的探索工具"
      （即第五部分的角色），这本身就是一条有价值的建模结论；
    · 若提升显著：也不等于直接上线 —— 还要看第八部分的期望损失、可解释性与监控成本。
""")

    # ── 分歧样本分析（交给第五部分仲裁、第八部分做策略）──
    # 两步必须分开：
    #   ① **筛选**哪些样本算分歧 —— 用风险十分位之差（|差| ≥ DIVERGE_GAP），
    #      这是"两个模型把同一客户放在相差三档以上的风险层"，尺度直观；
    #   ② **命名**分歧方向 —— 一律用 PD 差（XGB_PD − 评分卡PD）的正负。
    # 不能把两步合成"十分位差正负即方向"：十分位序号越大风险越低，gap ≥ 3 实际是
    # XGB 给的风险更低（更宽松）。早期的实现与随之写下的结论就是在这里反了方向
    # （第五部分的双模型审计 table_dual_label_audit.csv 发现并留证）。
    rank_x = pd.Series(p_xgb).rank(ascending=False).values
    rank_s = pd.Series(p_sc).rank(ascending=False).values
    dec_x = np.minimum((rank_x - 1) // (len(y) / 10), 9).astype(int) + 1
    dec_s = np.minimum((rank_s - 1) // (len(y) / 10), 9).astype(int) + 1
    gap = dec_x - dec_s
    pd_gap = p_xgb - p_sc
    direction = np.where(np.abs(gap) < DIVERGE_GAP, '基本一致',
                         np.where(pd_gap > 0, 'XGB更保守(PD更高)', 'XGB更宽松(PD更低)'))
    dual = pd.DataFrame({
        'Id': df_valid.index, '真实标签': y,
        'XGB_PD': np.round(p_xgb, 8), '评分卡PD': np.round(p_sc, 8),
        '评分卡分数': np.round(score_sc, 2),
        'XGB十分位': dec_x, '评分卡十分位': dec_s, '十分位差(XGB-评分卡)': gap,
        'PD差(XGB-评分卡)': np.round(pd_gap, 8),
        '分歧方向': direction,
    })
    # 自检：十分位差与 PD 差"同号"的样本即为矛盾（十分位差为正本应对应 PD 差为负）。
    # 正常应为 0；若不为 0，说明阈值附近的桶边界造成了少数样本的十分位与 PD 不一致，
    # 这时仍以 PD 差为准（方向的定义就是"谁给的 PD 更高"）。
    n_contra = int(((np.abs(gap) >= DIVERGE_GAP) & (np.sign(pd_gap) == np.sign(gap))).sum())

    g = dual.groupby('分歧方向').agg(
        样本数=('真实标签', 'size'), 违约数=('真实标签', 'sum'),
        实际违约率=('真实标签', 'mean'), 平均XGB_PD=('XGB_PD', 'mean'),
        平均评分卡PD=('评分卡PD', 'mean'))
    g = g.reindex(['XGB更保守(PD更高)', '基本一致', 'XGB更宽松(PD更低)']).dropna(how='all')
    g = g.reset_index()
    g['样本占比'] = (g['样本数'] / len(dual)).round(4)
    g['XGB校准误差(pp)'] = ((g['平均XGB_PD'] - g['实际违约率']) * 100).round(3)
    g['评分卡校准误差(pp)'] = ((g['平均评分卡PD'] - g['实际违约率']) * 100).round(3)
    for c in ['实际违约率', '平均XGB_PD', '平均评分卡PD']:
        g[c] = g[c].round(5)
    print("  双模型分歧分组（筛选：|风险十分位差| ≥ %d；方向：按 PD 差命名）：" % DIVERGE_GAP)
    print(g.to_string(index=False))

    big = dual[dual['分歧方向'] != '基本一致']
    worse = g[g['分歧方向'] != '基本一致']
    if len(worse):
        xgb_mae = float(worse['XGB校准误差(pp)'].abs().mean())
        sc_mae = float(worse['评分卡校准误差(pp)'].abs().mean())
        closer = 'XGBoost' if xgb_mae < sc_mae else '评分卡'
        rows_txt = '\n'.join(
            f"      · {r['分歧方向']}：{int(r['样本数']):,} 条，实际违约率 {r['实际违约率']:.4%}，"
            f"XGB 平均 PD {r['平均XGB_PD']:.4%}（偏差 {r['XGB校准误差(pp)']:+.2f}pp）、"
            f"评分卡 {r['平均评分卡PD']:.4%}（偏差 {r['评分卡校准误差(pp)']:+.2f}pp）"
            for _, r in worse.iterrows())
        verdict_txt = (
            f"    · 两组分歧的校准误差对比（平均绝对值 {xgb_mae:.2f}pp vs {sc_mae:.2f}pp）"
            f"指向 **{closer}**：\n"
            f"      分歧不是\"XGBoost 过度保守/过度激进\"，而是**评分卡在这批样本上系统性偏了**"
            f" —— 它只含 7 个变量、\n"
            f"      且强制单调 + WoE 线性，遇到\"额度用满但历史干净\"\"账户多但从未逾期\"这类样本就会判偏。\n"
            f"    · 因此第八部分**不能**设计成\"双模型不一致就转人工\"：那等于按评分卡的偏误筛选客户。\n"
            f"      正确用法是把分歧率当作\"评分卡失效指示器\"，在分歧样本上以 XGBoost 为主；\n"
            f"      逐样本的分歧归因（哪个变量的贡献差最大、结构性缺口占多少）由第五部分完成。")
    else:
        verdict_txt = ("    · 本次没有样本落入分歧区（两个模型的风险分层高度一致），"
                       "因此无需讨论分歧处置。\n"
                       "      若后续重训后出现分歧，本脚本会按同样的口径（PD 差）命名方向并给出校准对比。")
    print(f"""
  ── 分歧样本的意义 ──
    · 分歧样本共 {len(big):,} 条（{_pct(len(big) / len(dual), 2)}）；
      筛选看十分位差（相对风险层），命名看 PD 差（绝对违约概率高低）：
{rows_txt}
{verdict_txt}
    · 口径自检：十分位差与 PD 差不同向的样本 {n_contra:,} 条。
      这类样本不算错误（相对排名与绝对 PD 本就可分），但方向必须只有一个定义，
      本脚本与第五部分统一以 PD 差为准。
""")

    _save_table(g, 'table_dual_model_disagreement.csv')
    _save_table(dual, 'table_dual_model_valid.csv')
    ci_df = pd.DataFrame([
        {'指标': 'ΔAUC(元 vs 评分卡)', '点估计': round(d_auc, 6), 'CI下': round(float(ci_auc[0]), 6),
         'CI上': round(float(ci_auc[1]), 6), 'bootstrap次数': int(len(boot_auc)),
         '显著': '是' if sig else '否'},
        {'指标': 'ΔKS', '点估计': round(d_ks, 6), 'CI下': round(float(ci_ks[0]), 6),
         'CI上': round(float(ci_ks[1]), 6), 'bootstrap次数': int(len(boot_ks)),
         '显著': '是' if ci_ks[0] > 0 else '否'},
    ])
    _save_table(ci_df, 'table_dual_model_significance.csv')

    # ── 可视化：双模型 PD 散点 + 分歧分布 ──
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    ax = axes[0]
    sub = dual.sample(min(6000, len(dual)), random_state=SEED)
    for lab, color, txt in [(0, 'steelblue', '正常'), (1, 'coral', '违约')]:
        s = sub[sub['真实标签'] == lab]
        ax.scatter(s['评分卡PD'], s['XGB_PD'], s=7, alpha=0.45, color=color,
                   label=f'{txt}(真实标签={lab})')
    lim = float(max(dual['评分卡PD'].quantile(0.995), dual['XGB_PD'].quantile(0.995)))
    ax.plot([0, lim], [0, lim], 'k--', linewidth=1.2, label='两模型一致线')
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel('评分卡 PD')
    ax.set_ylabel('XGBoost PD')
    ax.set_title('双模型 PD 对照（随机抽样 6,000 条）', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    vc = dual['分歧方向'].value_counts()
    colors = ['coral' if '保守' in k else ('steelblue' if '宽松' in k else 'lightgray')
              for k in vc.index]
    ax.bar(range(len(vc)), vc.values, color=colors, alpha=0.85, edgecolor='black')
    for i, (k, v) in enumerate(vc.items()):
        ax.text(i, v + max(vc.values) * 0.015, f'{v:,}\n({v / len(dual):.1%})',
                ha='center', fontsize=9)
    ax.set_xticks(range(len(vc)))
    ax.set_xticklabels([k.replace('(', '\n(') for k in vc.index], fontsize=9)
    ax.set_ylabel('样本数')
    ax.set_title('双模型分歧分布（|十分位差| ≥ %d，方向按 PD 差）' % DIVERGE_GAP, fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    plt.suptitle('XGBoost vs 评分卡：一致性与分歧', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _finish_figure(fig, f'{FIG_PREFIX}fig05_dual_model.png')

    return {'delta_auc': d_auc, 'delta_ks': d_ks, 'ci_auc': ci_auc, 'ci_ks': ci_ks,
            'significant': sig, 'disagreement': g, 'dual': dual,
            'scorecard_pd': p_sc, 'scorecard_score': score_sc}


# ─────────────────── 选项 10：成本敏感评估 ───────────────────

def _cost_curve(p, y):
    """
    成本—阈值曲线的原料：把样本按 PD 升序排，返回每个"批准前 i 个"位置上的
    (批准数, 阈值, FN, FP)。O(n log n) 一次扫完，后面查任意成本比都只是数组运算。

    约定：批准 = (PD < 阈值)；FN = 批准了坏客户（漏放），FP = 拒了好客户（误拒）。
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=int)
    n = len(p)
    order = np.argsort(p, kind='mergesort')
    ys = y[order]
    i = np.arange(n + 1)
    fn = np.concatenate([[0], np.cumsum(ys)])          # 前 i 个里的坏客户
    fp = (n - i) - (int(ys.sum()) - fn)                # 被拒的好客户
    thr = np.concatenate([[p[order[0]]], p[order]])
    return i, thr, fn, fp


def _cost_at(p, y, thr, c):
    """固定阈值下的成本明细：cost = c·FN + FP（1 个误拒 = 1 单位）"""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=int)
    approve = p < thr
    n_bad = max(int((y == 1).sum()), 1)
    n_good = max(int((y == 0).sum()), 1)
    fn = int((approve & (y == 1)).sum())
    fp = int(((~approve) & (y == 0)).sum())
    return {'阈值': float(thr), '通过率': float(approve.mean()),
            '漏放FN': fn, '误拒FP': fp,
            '漏放率': fn / n_bad, '误拒率': fp / n_good,
            '成本': c * fn + fp, '成本/千人': (c * fn + fp) / len(p) * 1000}


def _best_threshold(p, y, c):
    """给定成本比 c，返回成本最小的阈值及其明细"""
    i, thr, fn, fp = _cost_curve(p, y)
    total = c * fn + fp
    k = int(np.argmin(total))
    n = len(p)
    n_bad = max(int((np.asarray(y) == 1).sum()), 1)
    n_good = max(int((np.asarray(y) == 0).sum()), 1)
    return {'阈值': float(thr[k]), '通过率': float(i[k] / n),
            '漏放FN': int(fn[k]), '误拒FP': int(fp[k]),
            '漏放率': float(fn[k] / n_bad), '误拒率': float(fp[k] / n_good),
            '成本': float(total[k]), '成本/千人': float(total[k] / n * 1000)}


def _cost_at_rate(p, y, rate, c):
    """固定容量（通过率）下的成本：业务常常先有通过率目标，再谈模型选择"""
    i, thr, fn, fp = _cost_curve(p, y)
    n = len(p)
    k = int(round(rate * n))
    k = min(max(k, 0), n)
    return {'通过率': rate, '阈值': float(thr[k]), '漏放FN': int(fn[k]), '误拒FP': int(fp[k]),
            '成本/千人': float((c * fn[k] + fp[k]) / n * 1000)}


def _scorecard_pd_cutoff(card_obj):
    """
    把评分卡的**分数**切分线换算成等价 PD 阈值：score = A − B·z，PD = 1/(1+e^{−z})。

    为什么要换算：成本分析必须在概率尺度上做（c·FN+FP 里的 FN 只与"是否坏客户"有关），
    而评分卡的上线切分线是分数（590.5 分），两者不能直接比。
    """
    cfg = card_obj['meta']['score_config']
    z = (float(cfg['A']) - float(card_obj['meta']['cutoff_score'])) / float(cfg['B'])
    return float(1.0 / (1.0 + np.exp(-z)))


def _bootstrap_cost_delta(p_x, p_s, y, thr_x, thr_s, c, n_boot=COST_BOOT, seed=SEED):
    """
    配对 bootstrap：同一批重抽索引下算两模型的每千人成本差。

    配对的意义与 ΔAUC 一致——两个模型面对同一批客户，逐样本成本差 d_i 的均值才是
    要估计的量；分别估两个均值再相减会丢掉相关性、放大方差。
    """
    y = np.asarray(y, dtype=int)
    n = len(y)
    cost_x = np.where(p_x < thr_x, np.where(y == 1, float(c), 0.0),
                      np.where(y == 0, 1.0, 0.0))
    cost_s = np.where(p_s < thr_s, np.where(y == 1, float(c), 0.0),
                      np.where(y == 0, 1.0, 0.0))
    d = cost_x - cost_s                                   # 逐样本成本差（单位同上）
    rng = np.random.default_rng(seed)
    boot = np.array([float(d[rng.integers(0, n, n)].mean()) * 1000 for _ in range(n_boot)])
    return {'delta': float(d.mean() * 1000), 'ci_low': float(np.percentile(boot, 2.5)),
            'ci_high': float(np.percentile(boot, 97.5)),
            'p_xgb_not_worse': float((boot <= 0).mean()),
            'significant': bool(np.percentile(boot, 2.5) > 0 or np.percentile(boot, 97.5) < 0),
            'n_boot': n_boot}


def _pick_by_cost(curve, c):
    """在已算好的成本曲线上按成本比 c 取最优点（O(n)，用于敏感性扫描）"""
    i, thr, fn, fp = curve
    total = c * fn + fp
    k = int(np.argmin(total))
    return float(thr[k]), k, int(fn[k]), int(fp[k]), float(total[k])


def cost_analysis(fit_res, eval_res, card_obj, df_train, df_valid,
                  c_main=COST_C_MAIN, verbose=True):
    """
    选项10：成本敏感评估 —— 误拒（FP）与漏放（FN）代价不对称时，模型与阈值还怎么选

    回答四个问题：
      ① 现行阈值（KS 最大点）在不对称成本下是不是仍然合理？
      ② 若按成本重选阈值，能省多少？两个模型的排名会不会翻转？
      ③ 在两个模型之间，"模型差距"和"阈值机会成本"哪个更大？
      ④ 给定通过率目标（容量约束）时，谁更便宜？这个差异统计上显著吗？

    纪律：本选项在**内部测试集**上评估成本；"部署口径"的阈值一律在**训练集**上选、
    再原样应用到测试集（与选项 4/5 的防泄漏约定一致），避免样本内乐观。
    """
    _hr("成本敏感评估：FN/FP 代价不对称时的模型与阈值")
    if fit_res is None or eval_res is None:
        print("  ⚠ 需要先完成选项 4 与选项 5。")
        return None
    if card_obj is None:
        print("  ⚠ 未找到评分卡对象，无法做双模型成本对比（请先运行第三部分选项 8）。")
        return None

    y = np.asarray(df_valid[TARGET].values, dtype=int)
    y_tr = np.asarray(df_train[TARGET].values, dtype=int)
    p_x = np.asarray(eval_res['pd_valid'], dtype=float)
    p_x_tr = np.asarray(eval_res['pd_train'], dtype=float)
    p_s = np.asarray(scorecard_pd(card_obj, df_valid)[0], dtype=float)
    p_s_tr = np.asarray(scorecard_pd(card_obj, df_train)[0], dtype=float)

    thr_x_cur = float(fit_res['cutoff_pd'])            # 现行：嵌套验证集 KS 最大点
    thr_s_cur = _scorecard_pd_cutoff(card_obj)         # 现行：评分卡 590.5 分换算的 PD

    # 训练集上的一次性扫描（阈值选择用；与成本比无关，只算一遍）
    curve_x_tr = _cost_curve(p_x_tr, y_tr)
    curve_s_tr = _cost_curve(p_s_tr, y_tr)

    base_x = _cost_at(p_x, y, thr_x_cur, 1.0)
    base_s = _cost_at(p_s, y, thr_s_cur, 1.0)
    print(f"""  口径：FN（批准坏客户）代价 = c，FP（拒好客户）代价 = 1，成本 = c·FN + FP；
        输出单位统一为"每千人成本（1 = 一次误拒）"，因此可直接与 c 对照。
  现行阈值（来自前序步骤，未按成本优化）：
    · XGBoost  PD = {thr_x_cur:.6f}（嵌套验证集 KS 最大点）→ 通过率 {base_x['通过率']:.2%}、
      FN {base_x['漏放FN']:,}（漏放率 {base_x['漏放率']:.1%}）、FP {base_x['误拒FP']:,}（误拒率 {base_x['误拒率']:.1%}）
    · 评分卡   {card_obj['meta']['cutoff_score']:.1f} 分 ≈ PD = {thr_s_cur:.6f} → 通过率 {base_s['通过率']:.2%}、
      FN {base_s['漏放FN']:,}（{base_s['漏放率']:.1%}）、FP {base_s['误拒FP']:,}（{base_s['误拒率']:.1%}）
  参考量级：EAD 10 万 × LGD 60% ÷ 边际利润 5 千 → c ≈ 12；÷3 千 → c ≈ 20。
""")

    # ── 表1：现行阈值在各成本比下的成本 ──
    rows = []
    for c in COST_C_GRID:
        for name, p, thr in [('XGBoost', p_x, thr_x_cur), ('评分卡', p_s, thr_s_cur)]:
            r = _cost_at(p, y, thr, c)
            rows.append({'成本比c': c, '模型': name, '阈值': round(r['阈值'], 6),
                         '通过率': round(r['通过率'], 4), '漏放FN': r['漏放FN'],
                         '误拒FP': r['误拒FP'], '成本/千人': round(r['成本/千人'], 1)})
    fixed = pd.DataFrame(rows)
    print("  【表1】现行阈值下的成本（每千人；c=1 时两个误差同价）")
    print(fixed.to_string(index=False))

    # ── 表2：若按成本重选阈值（样本内最优，仅作参照）──
    rows = []
    for c in COST_C_GRID:
        for name, p, thr in [('XGBoost', p_x, thr_x_cur), ('评分卡', p_s, thr_s_cur)]:
            b = _best_threshold(p, y, c)
            cur = _cost_at(p, y, thr, c)
            rows.append({'成本比c': c, '模型': name, '最优阈值': round(b['阈值'], 6),
                         '通过率': round(b['通过率'], 4), '漏放FN': b['漏放FN'],
                         '误拒FP': b['误拒FP'], '成本/千人': round(b['成本/千人'], 1),
                         '相对现行省下': round(cur['成本/千人'] - b['成本/千人'], 1)})
    optimal = pd.DataFrame(rows)
    print()
    print("  【表2】成本最优阈值（样本内最优，用来衡量“阈值定错”的代价，不作为上线阈值）")
    print(optimal.to_string(index=False))

    # ── 表3：部署口径（训练集选阈值、测试集评成本）──
    rows = []
    for c in COST_C_GRID:
        tx, kx, fnx, fpx = _pick_by_cost(curve_x_tr, c)[:4]
        ts, ks_, fns, fps = _pick_by_cost(curve_s_tr, c)[:4]
        rx = _cost_at(p_x, y, tx, c)
        rs = _cost_at(p_s, y, ts, c)
        rows.append({'成本比c': c, 'XGB阈值': round(tx, 6), 'XGB通过率': round(rx['通过率'], 4),
                     'XGB成本/千人': round(rx['成本/千人'], 1),
                     '卡阈值': round(ts, 6), '卡通过率': round(rs['通过率'], 4),
                     '卡成本/千人': round(rs['成本/千人'], 1),
                     'Δ成本(XGB-卡)': round(rx['成本/千人'] - rs['成本/千人'], 1)})
    deploy = pd.DataFrame(rows)
    print()
    print("  【表3】部署口径：阈值在训练集上按成本选、成本在内部测试集上评")
    print(deploy.to_string(index=False))

    # ── 表4：固定容量 ──
    rows = []
    for c in COST_C_GRID:
        rx = _cost_at_rate(p_x, y, COST_CAPACITY, c)
        rs = _cost_at_rate(p_s, y, COST_CAPACITY, c)
        rows.append({'成本比c': c, '通过率': COST_CAPACITY,
                     'XGB漏放': rx['漏放FN'], 'XGB误拒': rx['误拒FP'],
                     'XGB成本/千人': round(rx['成本/千人'], 1),
                     '卡漏放': rs['漏放FN'], '卡误拒': rs['误拒FP'],
                     '卡成本/千人': round(rs['成本/千人'], 1),
                     'Δ成本(XGB-卡)': round(rx['成本/千人'] - rs['成本/千人'], 1)})
    capacity = pd.DataFrame(rows)
    print()
    print(f"  【表4】固定容量：两个模型都按通过率 {COST_CAPACITY:.0%} 卡（最公平的模型比较）")
    print(capacity.to_string(index=False))

    # ── 表5：Δ成本（现行阈值）的配对 bootstrap ──
    boot_rows = []
    for c in [1, 5, 10, 20]:
        bt = _bootstrap_cost_delta(p_x, p_s, y, thr_x_cur, thr_s_cur, c)
        boot_rows.append({'成本比c': c, 'Δ成本(XGB-卡)': round(bt['delta'], 2),
                          '95%CI下': round(bt['ci_low'], 2), '95%CI上': round(bt['ci_high'], 2),
                          'P(XGB不更差)': round(bt['p_xgb_not_worse'], 3),
                          '显著': '是' if bt['significant'] else '否',
                          '更便宜': 'XGBoost' if bt['delta'] < 0 else '评分卡'})
    ci_tab = pd.DataFrame(boot_rows)
    print()
    print(f"  【表5】现行阈值下两模型成本差的配对 bootstrap（{COST_BOOT} 次，seed={SEED}）")
    print(ci_tab.to_string(index=False))

    # ── 模型差距 vs 阈值机会成本 ──
    rows = []
    for c in COST_C_GRID:
        bx = _best_threshold(p_x, y, c)
        bs = _best_threshold(p_s, y, c)
        cur_x = _cost_at(p_x, y, thr_x_cur, c)
        cur_s = _cost_at(p_s, y, thr_s_cur, c)
        gap_model = bs['成本/千人'] - bx['成本/千人']
        gap_thr = ((cur_x['成本/千人'] - bx['成本/千人']) + (cur_s['成本/千人'] - bs['成本/千人'])) / 2
        rows.append({'成本比c': c, '模型差距(每千人)': round(gap_model, 1),
                     '阈值机会成本(每千人)': round(gap_thr, 1),
                     '阈值/模型': round(gap_thr / gap_model, 1) if gap_model else np.nan})
    gap_tab = pd.DataFrame(rows)
    print()
    print("  【表6】模型差距 vs 阈值机会成本（谁更值钱）")
    print(gap_tab.to_string(index=False))

    # ── 敏感性：两条口径的"排名翻转" ──
    # ① 现行阈值：Δ(c) = c·(FNx−FNs) + (FPx−FPs) 对 c 线性，可直接解出临界点
    fn_x, fp_x = base_x['漏放FN'], base_x['误拒FP']
    fn_s, fp_s = base_s['漏放FN'], base_s['误拒FP']
    den = fn_x - fn_s
    c_star = (fp_s - fp_x) / den if den else np.nan
    # ② 部署口径：两个模型各自按成本重选阈值，看表 3 的 Δ 是否变号
    dep_min = float(deploy['Δ成本(XGB-卡)'].min())
    dep_max = float(deploy['Δ成本(XGB-卡)'].max())
    if c_star == c_star:
        cur_flip_txt = (f"现行阈值下，两个模型成本相等的临界点是 c* ≈ {c_star:.1f}"
                        f"（c < {c_star:.1f} 评分卡更省，c > {c_star:.1f} XGBoost 更省）")
    else:
        cur_flip_txt = "现行阈值下，两个模型的成本差与 c 无关（FN/FP 之差为零）"
    if dep_max < 0:
        dep_flip_txt = (f"按成本重调阈值（部署口径）后，表 3 的 {len(deploy)} 个成本比全部是 "
                        f"XGBoost 更省（Δ 从 {dep_min:.1f} 到 {dep_max:+.1f}/千人），没有翻转")
    elif dep_min > 0:
        dep_flip_txt = (f"按成本重调阈值后，{len(deploy)} 个成本比全部是评分卡更省"
                        f"（Δ 从 {dep_min:+.1f} 到 {dep_max:.1f}/千人），没有翻转")
    else:
        dep_flip_txt = (f"按成本重调阈值后仍有翻转：Δ 在 {dep_min:+.1f} ~ {dep_max:+.1f}/千人 之间变号，"
                        f"翻转点见 table_cost_deploy.csv")

    # ── 结论 ──
    fixed_main = fixed[fixed['成本比c'] == c_main]
    fx = fixed_main[fixed_main['模型'] == 'XGBoost'].iloc[0]
    fs = fixed_main[fixed_main['模型'] == '评分卡'].iloc[0]
    best_x_main = optimal[(optimal['成本比c'] == c_main) & (optimal['模型'] == 'XGBoost')].iloc[0]
    gap_main = gap_tab[gap_tab['成本比c'] == c_main].iloc[0]
    cap_main = capacity[capacity['成本比c'] == c_main].iloc[0]
    ci_main = ci_tab[ci_tab['成本比c'] == c_main].iloc[0]
    ratio_main = float(gap_main['阈值/模型'])
    if ratio_main >= 1:
        ratio_txt = f"是模型差距的 {ratio_main:.1f} 倍——这一档里“阈值比模型更值钱”"
    else:
        ratio_txt = f"约为模型差距的 {ratio_main:.1f} 倍——这一档两者量级相当，模型差距略大"
    print(f"""
  ── 结论（c = {c_main} 为主口径；换成 c = {COST_C_ALT} 的读法见上表）──
    ① 现行阈值不是成本最优：XGBoost 在 c={c_main} 下应把阈值放到 {best_x_main['最优阈值']:.6f}
       （通过率 {best_x_main['通过率']:.2%}），现行 {thr_x_cur:.6f}（{fx['通过率']:.2%}）——
       多花的成本约 {best_x_main['相对现行省下']:.1f}/千人，相当于把
       {best_x_main['通过率'] * 100 - fx['通过率'] * 100:.1f} 个百分点的客户挡在门外。
       KS 最大点只保证"好坏分离度最大"，不保证"成本最小"。
    ② 现行阈值下，两个模型的成本是 {fx['成本/千人']:.1f} vs {fs['成本/千人']:.1f}/千人
       （Δ = {fx['成本/千人'] - fs['成本/千人']:+.1f}，bootstrap 95%CI
       [{ci_main['95%CI下']:+.1f}, {ci_main['95%CI上']:+.1f}]，
       {'显著' if ci_main['显著'] == '是' else '不显著'}）。
       也就是说：光看 AUC（Δ = {float(eval_res['m_valid']['auc']) - float(card_obj['metrics']['valid_auc']):+.4f}）
       说"XGBoost 更好"，在成本口径下并不足以支撑"部署哪个"——要看 c 落在哪一段。
    ③ 谁更值钱：c={c_main} 时两模型的成本差距是 {gap_main['模型差距(每千人)']:.1f}/千人，
       而"阈值没按成本调"的机会成本是 {gap_main['阈值机会成本(每千人)']:.1f}/千人，
       {ratio_txt}。
    ④ 固定容量（通过率 {COST_CAPACITY:.0%}）下：XGBoost 漏放 {int(cap_main['XGB漏放']):,}、
       误拒 {int(cap_main['XGB误拒']):,}；评分卡 {int(cap_main['卡漏放']):,} / {int(cap_main['卡误拒']):,}，
       Δ = {cap_main['Δ成本(XGB-卡)']:+.1f}/千人。这是最干净的模型比较（同一通过率，不掺阈值差异）。
    ⑤ 敏感性：{cur_flip_txt}；{dep_flip_txt}。
       两句话不矛盾：现行 XGBoost 阈值比成本最优更保守（通过率低约
       {best_x_main['通过率'] * 100 - fx['通过率'] * 100:.1f} 个百分点），所以低 c 时"少批客户"的代价先显现，
       看起来评分卡更省；把阈值按成本重调之后，这个假象就消失了。

  ── 怎么读 / 怎么用 ──
    · "成本/千人"是相对单位（1 = 一次误拒），换成金额：乘以边际利润 m 即可；
      漏放的真实金额 = c × m = EAD × LGD，与口径自洽。
    · c 必须业务给：EAD×LGD÷边际利润。不要用单点 c 下结论，至少看 c∈[5, 40] 这一段。
    · 最优阈值有解析式：PD 已校准时"批准当且仅当 PD < 1/(1+c)"（c=10 → 9.09%）。
      实证最优与它的差异主要来自 isotonic 校准产生的并列值（阈值落在平台上）。
    · 本表的最优阈值是**样本内**参照；上线阈值要用表 3 的部署口径（训练集选、测试集评）。
    · 第八部分应以此为依据重新定切分线，而不是沿用 {thr_x_cur:.6f}。
""")

    _save_table(fixed, 'table_cost_fixed.csv')
    _save_table(optimal, 'table_cost_optimal.csv')
    _save_table(deploy, 'table_cost_deploy.csv')
    _save_table(capacity, 'table_cost_capacity.csv')
    _save_table(ci_tab, 'table_cost_ci.csv')
    _save_table(gap_tab, 'table_cost_gap.csv')

    _plot_cost_curves(p_x, p_s, y, thr_x_cur, thr_s_cur,
                      _pick_by_cost(curve_x_tr, c_main)[0],
                      _pick_by_cost(curve_s_tr, c_main)[0],
                      c_main, deploy, fixed)

    return {'c_main': c_main, 'c_grid': list(COST_C_GRID),
            'thr_xgb_current': thr_x_cur, 'thr_sc_current': thr_s_cur,
            'deploy_thr_xgb': float(_pick_by_cost(curve_x_tr, c_main)[0]),
            'deploy_thr_sc': float(_pick_by_cost(curve_s_tr, c_main)[0]),
            'fixed': fixed, 'optimal': optimal, 'deploy': deploy,
            'capacity': capacity, 'ci': ci_tab, 'gap': gap_tab,
            'crossover_c': float(c_star) if c_star == c_star else None,
            'deploy_delta_range': (dep_min, dep_max),
            'capacity_rate': COST_CAPACITY}


def _plot_cost_curves(p_x, p_s, y, thr_x_cur, thr_s_cur, thr_x_dep, thr_s_dep,
                      c_main, deploy, fixed):
    """左：成本—通过率曲线（c_main）；右：各 c 下的 Δ成本（现行阈值 vs 部署口径）"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    n = len(y)

    ax = axes[0]
    for name, p, color in [('XGBoost', p_x, 'coral'), ('评分卡', p_s, 'steelblue')]:
        i, thr, fn, fp = _cost_curve(p, y)
        cost = (c_main * fn + fp) / n * 1000
        ax.plot(i / n * 100, cost, '-', color=color, linewidth=2, label=f'{name} 成本曲线')
        # 现行阈值点
        r_cur = _cost_at(p, y, thr_x_cur if name == 'XGBoost' else thr_s_cur, c_main)
        ax.scatter([r_cur['通过率'] * 100], [r_cur['成本/千人']], s=70, marker='o',
                   color=color, edgecolor='black', zorder=4)
        # 部署最优阈值点
        r_opt = _cost_at(p, y, thr_x_dep if name == 'XGBoost' else thr_s_dep, c_main)
        ax.scatter([r_opt['通过率'] * 100], [r_opt['成本/千人']], s=140, marker='*',
                   color=color, edgecolor='black', zorder=5)
    ax.set_xlabel('通过率 (%)')
    ax.set_ylabel('每千人成本（1 = 一次误拒）')
    ax.set_title(f'成本—通过率曲线（c = {c_main}:1；圆点=现行阈值，星号=成本最优）', fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    x = np.arange(len(deploy))
    piv = fixed.pivot(index='成本比c', columns='模型', values='成本/千人')
    d_cur = (piv['XGBoost'] - piv['评分卡']).reindex(deploy['成本比c']).values
    d_dep = deploy['Δ成本(XGB-卡)'].values
    w = 0.38
    ax.bar(x - w / 2, d_cur, w, label='现行阈值（KS / 590.5 分）',
           color='lightcoral', edgecolor='black', alpha=0.9)
    ax.bar(x + w / 2, d_dep, w, label='部署口径（按成本重选阈值）',
           color='steelblue', edgecolor='black', alpha=0.9)
    ax.axhline(0, color='black', linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(c)) for c in deploy['成本比c']], fontsize=9)
    ax.set_xlabel('成本比 c = C_FN / C_FP')
    ax.set_ylabel('Δ成本(XGBoost - 评分卡)/千人')
    ax.set_title('谁更省：负值 = XGBoost 更省；现行阈值下低 c 会翻转', fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('成本敏感评估：模型选择依赖成本比，阈值机会成本往往更大', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    _finish_figure(fig, f'{FIG_PREFIX}fig07_cost_curve.png')


# ─────────────────── 选项 7：特征重要度与方向交接 ───────────────────

def show_importance(fit_res, df_train):
    """
    选项7：特征重要度（gain/cover/weight）并与先验方向、OLS 系数对照

    这是**交接给第五部分**的表：XGBoost 只给出"谁重要"，不给出方向；
    方向要由 SHAP/ALE 去补，并与第三部分 OLS(M3) 的符号对照。
    """
    _hr("特征重要度与方向交接")
    if fit_res is None:
        print("  ⚠ 尚未拟合模型，请先运行选项 4。")
        return None
    booster = fit_res['model'].get_booster()
    cols = list(FEATURE_COLS)

    def _imp(kind):
        raw = booster.get_score(importance_type=kind)
        out = {}
        for k, v in raw.items():
            if k in cols:
                out[k] = v
            elif isinstance(k, str) and k.startswith('f') and k[1:].isdigit() \
                    and int(k[1:]) < len(cols):
                out[cols[int(k[1:])]] = v          # sklearn 接口下偶见 f0/f1 形式
        return pd.Series(out).reindex(cols).fillna(0.0)

    gain, cover, weight = _imp('gain'), _imp('cover'), _imp('weight')
    sign_map = {1: '正(+)', -1: '负(−)', 0: '—'}
    tab = pd.DataFrame({
        '变量': cols,
        '中文名': [VAR_CN.get(c, c) for c in cols],
        '增益占比%': (gain / gain.sum() * 100).round(3).values,
        '分裂次数': weight.astype(int).values,
        '平均覆盖': (cover / weight.replace(0, np.nan)).round(0).values,
        '先验方向': [sign_map.get(P3.EXPECTED_SIGN.get(c, 0), '—') for c in cols],
    }).sort_values('增益占比%', ascending=False).reset_index(drop=True)

    # ── 与第三部分 OLS(M3) 系数方向对照（表存在则读入）──
    ols_path = _first_existing([os.path.join(PART3_TABLE_DIR, 'table_ols_coef.csv'),
                                os.path.join(OUTPUT_DIR, 'table_ols_coef.csv')])
    if ols_path is not None:
        try:
            ols = pd.read_csv(ols_path, encoding='utf-8-sig')
            m3 = ols[ols['模型'].astype(str).str.contains('M3')][['变量', '系数', '显著性']]
            m3 = m3.rename(columns={'系数': 'OLS(M3)系数', '显著性': 'OLS显著性'})
            tab = tab.merge(m3, on='变量', how='left')
            tab['OLS方向'] = np.where(tab['OLS(M3)系数'] > 0, '正(+)',
                                   np.where(tab['OLS(M3)系数'] < 0, '负(−)', '—'))
            print(f"  已读入第三部分 OLS 系数表：{ols_path}")
        except Exception as e:
            print(f"  ⚠ 读取 OLS 系数表失败（{e}），跳过方向对照。")
    else:
        print("  未找到 table_ols_coef.csv，跳过与 OLS 的方向对照。")

    print("\n  特征重要度（gain 降序）：")
    print(tab.to_string(index=False))
    print(f"""
  ── 怎么读这张表 ──
    · gain = 该特征带来的平均损失下降（比重最大，最能反映"有用程度"）；
      cover = 受该特征分裂影响的平均样本数（反映"影响面"）；
      weight = 分裂次数（受取值种类数影响，连续变量天然偏高，不宜单独解读）。
    · 树模型的重要度**只有大小、没有方向**：重要度第 1 名也可能与违约负相关。
      方向必须由第五部分的 SHAP / ALE 给出，并与第三部分 OLS(M3) 的符号逐项对照。
    · 共线变量（三个逾期次数、额度使用率与越界标志位）之间的 gain 会被摊薄，
      某项偏低不等于它不重要 —— 这是"只看一次树模型重要度就下结论"最常见的错误。
    · 本表就是第五部分的输入清单：优先对 gain 前 5 名 + 双模型分歧最大的变量做 SHAP/ALE。
""")
    _save_table(tab, 'table_xgb_importance.csv')

    # ── 可视化 ──
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    ax = axes[0]
    t = tab.sort_values('增益占比%')
    ax.barh(t['中文名'].astype(str), t['增益占比%'], color='steelblue', alpha=0.85,
            edgecolor='black')
    for i, v in enumerate(t['增益占比%']):
        ax.text(v + max(t['增益占比%'].max() * 0.015, 0.05), i, f'{v:.2f}%', va='center',
                fontsize=8)
    ax.set_xlabel('增益占比 (%)')
    ax.set_title('XGBoost 特征重要度（gain）', fontsize=12)
    ax.grid(True, alpha=0.3, axis='x')

    ax = axes[1]
    t2 = tab.sort_values('分裂次数')
    ax.barh(t2['中文名'].astype(str), t2['分裂次数'], color='coral', alpha=0.85,
            edgecolor='black')
    for i, v in enumerate(t2['分裂次数']):
        ax.text(v + max(t2['分裂次数'].max() * 0.015, 0.5), i, f'{int(v)}', va='center',
                fontsize=8)
    ax.set_xlabel('分裂次数 (weight)')
    ax.set_title('特征使用频次（weight）', fontsize=12)
    ax.grid(True, alpha=0.3, axis='x')
    plt.suptitle('XGBoost 特征重要度（交接给第五部分做方向解释）', fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _finish_figure(fig, f'{FIG_PREFIX}fig06_importance.png')
    return tab


# ─────────────────── 选项 8：导出 ───────────────────

def export_artifacts(fit_res, eval_res, cmp_res, imp_tab, card_obj, df_train, df_valid, df_test,
                     cost_res=None):
    """选项8：固化模型对象并输出预测结果（供第五、八部分复用）"""
    _hr("导出模型对象与预测结果")
    if fit_res is None or eval_res is None:
        print("  ⚠ 需要先完成选项 4 与选项 5。")
        return None

    model, iso = fit_res['model'], fit_res['calibrator']
    base_auc = float(card_obj['metrics']['valid_auc']) if card_obj is not None else None
    base_ks = float(card_obj['metrics']['valid_ks']) if card_obj is not None else None
    m_va, m_tr = eval_res['m_valid'], eval_res['m_train']

    obj = {
        'meta': {
            'part': '第四部分 机器学习模型：XGBoost + 交叉验证 + KS/AUC/PSI',
            'exported_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'train_rows': int(len(df_train)),
            'train_bad_rate': float(df_train[TARGET].mean()),
            'seed': SEED,
            'nested_valid_ratio': NESTED_VALID_RATIO,
            'n_estimators_final': int(fit_res['n_trees']),
            'cutoff_pd': float(fit_res['cutoff_pd']),
            'cutoff_source': '嵌套验证集（训练集内部）的 KS 最大点，未使用内部测试集',
            'calibration': f"isotonic，拟合于嵌套验证集"
                           f"（Brier {fit_res['brier_raw']:.6f} → {fit_res['brier_cal']:.6f}）",
            'imbalance_handling': '不做重采样、不设 scale_pos_weight（保持 PD 与评分卡可比）',
            'hpo': _hpo_summary(fit_res.get('tuning_info')),
            'missing_route': '保留原始缺失值（MonthlyIncome / NumberOfDependents），树模型原生处理',
            'note': '缺失方向学习自"历史外生缺失"；上线后若缺失可由申请人控制，该方向不可依赖，'
                    '须按月监控缺失率漂移（见第三部分选项 10 的博弈审计）',
        },
        'features': list(FEATURE_COLS),
        'excluded_columns': dict(EXCLUDED_COLS),
        'params': dict(fit_res['params']),
        'model': model,
        'calibrator': iso,
        'importance': (imp_tab.to_dict(orient='list') if imp_tab is not None else None),
        'metrics': {
            'valid_auc': float(m_va['auc']), 'valid_ks': float(m_va['ks']),
            'valid_gini': float(m_va['gini']),
            'train_auc': float(m_tr['auc']), 'train_ks': float(m_tr['ks']),
            'pd_psi': float(eval_res['psi']),
            'mean_pd': float(eval_res['mean_pd']), 'actual_bad_rate': float(eval_res['actual']),
            'scorecard_valid_auc': base_auc, 'scorecard_valid_ks': base_ks,
            'delta_auc': (float(cmp_res['delta_auc']) if cmp_res else None),
            'delta_auc_ci': ([float(x) for x in cmp_res['ci_auc']] if cmp_res else None),
            'delta_auc_significant': (bool(cmp_res['significant']) if cmp_res else None),
        },
        # 成本敏感评估（选项 10 的产物，可能为 None）：第八部分据此重定切分线
        'cost': ({'c_main': cost_res['c_main'], 'capacity_rate': cost_res['capacity_rate'],
                  'thr_xgb_current': cost_res['thr_xgb_current'],
                  'thr_sc_current': cost_res['thr_sc_current'],
                  'deploy_thr_xgb': cost_res['deploy_thr_xgb'],
                  'deploy_thr_sc': cost_res['deploy_thr_sc'],
                  'crossover_c': cost_res['crossover_c'],
                  'note': '成本比 c = (EAD×LGD)/边际利润；成本 = c·FN + FP，1 个误拒 = 1 单位。'
                          'deploy_thr_* 是在训练集上按成本选、在内部测试集上评估的阈值，'
                          '可直接作为第八部分的候选切分线；上线阈值仍需按真实 EAD/LGD 复核。'}
                 if cost_res is not None else None),
    }
    if SAVE_OBJECTS:
        _save_pickle(obj, 'xgb_objects.pkl')

    rows = []
    for name, df, fname in [('内部测试集', df_valid, 'credit_valid_xgb_scored.csv'),
                            ('cs-test 无标签测试集', df_test, 'credit_test_xgb_scored.csv')]:
        X = build_features(df)
        p_raw = model.predict_proba(X)[:, 1]
        p_cal = iso.predict(p_raw)
        out = pd.DataFrame({
            'Id': df.index if df.index.name else np.arange(len(df)),
            'XGB_PD': np.round(p_cal, 8), 'XGB_PD_原始': np.round(p_raw, 8),
        })
        out['风险十分位'] = pd.qcut(pd.Series(p_cal).rank(method='first', ascending=False), 10,
                                labels=[f'D{i}' for i in range(1, 11)]).astype(str).values
        out['是否拒绝'] = (p_cal >= fit_res['cutoff_pd']).astype(int)
        if TARGET in df.columns and df[TARGET].notna().all():
            out['真实标签'] = df[TARGET].values
        if card_obj is not None:                    # 与评分卡并列，第八部分融合直接可用
            p_sc, sc = scorecard_pd(card_obj, df)
            out['评分卡PD'] = np.round(p_sc, 8)
            out['评分卡分数'] = np.round(sc, 2)
        _ensure_dirs(DATA_DIR)
        path = os.path.join(DATA_DIR, fname)
        out.to_csv(path, index=False, encoding='utf-8-sig')
        rows.append({'数据集': name, '文件': fname, '行数': f'{len(out):,}',
                     '拒绝率': _pct(float(out['是否拒绝'].mean()), 2),
                     '平均PD': _pct(float(out['XGB_PD'].mean()), 3)})
        print(f"  [预测已保存] {path}  ({len(out):,} 行)")

    print()
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"""
  ── 交付物清单（output/{SCRIPT_NAME}/ 下按类型分目录）──
    data/（对象与预测）
    · data/xgb_objects.pkl                模型 + 特征口径 + 参数 + 校准器 + 指标 + 重要度
                                          （第五/八部分直接 pickle.load 复用，禁止重新拟合）
    · data/credit_valid_xgb_scored.csv    内部测试集预测（XGB_PD / 十分位 / 是否拒绝 / 评分卡PD / 真实标签）
    · data/credit_test_xgb_scored.csv     cs-test 预测（同上，无真实标签）
    tables/（表格）
    · tables/table_xgb_tuning.csv         超参数搜索结果（CV AUC 排序）
    · tables/table_xgb_metrics.csv        AUC/Gini/KS（训练集 vs 内部测试集）
    · tables/table_xgb_cutoff.csv         KS 阈值下的混淆矩阵与 Lift
    · tables/table_xgb_deciles.csv        风险十分位表
    · tables/table_xgb_calibration.csv    PD 校准表
    · tables/table_xgb_psi_detail.csv     PD 分布 PSI 分箱明细
    · tables/table_dual_model_valid.csv   双模型逐样本对照（第八部分融合的输入）
    · tables/table_dual_model_disagreement.csv / table_dual_model_significance.csv
    · tables/table_xgb_importance.csv     特征重要度（第五部分的输入清单）
    · tables/table_cost_fixed.csv         现行阈值在各成本比下的成本（选项 10）
    · tables/table_cost_optimal.csv       成本最优阈值（样本内参照）
    · tables/table_cost_deploy.csv        部署口径：训练集选阈值、测试集评成本
    · tables/table_cost_capacity.csv      固定通过率下两模型的 FN/FP/成本
    · tables/table_cost_ci.csv            Δ成本（现行阈值）的配对 bootstrap
    · tables/table_cost_gap.csv           模型差距 vs 阈值机会成本
    figs/（图像）
    · figs/{FIG_PREFIX}fig01 ~ fig06         搜索 / ROC-KS / 分层校准 / PD-PSI / 双模型 / 重要度
    · figs/{FIG_PREFIX}fig07_cost_curve.png  成本—通过率曲线与 Δ成本（选项 10）
""")
    return obj


# ─────────────────── 搜索信息的两个小工具 ───────────────────

def _hpo_summary(info):
    """把搜索信息压缩成可写入 pkl 的字典（缺失时返回 None，兼容旧对象）"""
    if not info:
        return None
    return {
        'engine': info.get('engine', 'random'),
        'n_candidates': len(info.get('candidate_pool', []) or []) or SEARCH_N_ITER,
        'resource_ladder': info.get('resource_ladder'),
        'top_k': HPO_TOP_K, 'repeat_seeds': HPO_REPEAT_SEEDS,
        'repeat_trees': HPO_REPEAT_TREES, 'one_se': HPO_ONE_SE,
        'selected_candidate': info.get('picked_id'),
        'rescored_best_candidate': info.get('best_id'),
        'one_se_threshold': info.get('one_se_threshold'),
        'cv_auc': info.get('cv_auc'), 'cv_std': info.get('cv_std'),
        'budget_trees': info.get('budget_trees'),
        'note': ('连续减半（资源=n_estimators）+ 多种子复评 + 一标准误规则；'
                 '候选池含先验配置，对数均匀采样'),
    }


def _hpo_line(info):
    """摘要里那一行搜索描述"""
    if not info:
        return f"{SEARCH_N_ITER} 组 × {CV_FOLDS} 折分层 CV（仅训练集）"
    if info.get('engine') == 'heuristic':
        return (f"启发式：{len(info.get('candidate_pool', []))} 候选 → 资源阶梯 "
                f"{info.get('resource_ladder')} → 决赛 {HPO_TOP_K} 个 × "
                f"{HPO_REPEAT_SEEDS + 1} 组折划分复评 → 一标准误选择"
                f"（约 {info.get('budget_trees', 0):,} 棵树，仅训练集）")
    return f"随机搜索 {SEARCH_N_ITER} 组 × {CV_FOLDS} 折分层 CV（仅训练集）"


# ─────────────────── 选项 9：结论摘要 ───────────────────

def show_summary(fit_res, eval_res, cmp_res, imp_tab, card_obj, cost_res=None):
    """选项9：汇总第四部分结论，并给出与第五、八部分的衔接约定"""
    _hr("第四部分 机器学习模型 —— 完整结论")
    if fit_res is None or eval_res is None:
        print("  尚未完成建模与评估，请先运行选项 4、5。")
        return
    m_va, m_tr = eval_res['m_valid'], eval_res['m_train']
    base_auc = float(card_obj['metrics']['valid_auc']) if card_obj is not None else np.nan
    base_ks = float(card_obj['metrics']['valid_ks']) if card_obj is not None else np.nan

    top3 = ('—' if imp_tab is None else
            '、'.join(imp_tab.head(3)['中文名'].astype(str)))
    print(f"""
  1. 模型与口径
     · XGBoost（tree_method=hist），{fit_res['n_trees']} 棵树
       参数：{fit_res['params']}
     · 特征 {len(FEATURE_COLS)} 个：10 个原始变量（保留缺失）+ 3 个结构标志位
     · 超参数搜索：{_hpo_line(fit_res.get('tuning_info'))}
     · 早停 / 校准 / 阈值：全部来自训练集内部 {_pct(NESTED_VALID_RATIO, 0)} 的嵌套验证集

  2. 判别力（内部测试集一次性评估）
     · XGBoost：AUC = {m_va['auc']:.5f}、Gini = {m_va['gini']:.5f}、KS = {m_va['ks']:.5f}
     · 评分卡：AUC = {base_auc:.5f}、KS = {base_ks:.5f}
     · ΔAUC = {m_va['auc'] - base_auc:+.5f}、ΔKS = {m_va['ks'] - base_ks:+.5f}
     · 泛化差距：训练集 AUC = {m_tr['auc']:.5f}（与测试集相差 {m_tr['auc'] - m_va['auc']:+.5f}）

  3. 提升是否显著（配对 bootstrap {N_BOOT} 次）
""")
    if cmp_res is not None:
        print(f"     · ΔAUC 95%CI [{cmp_res['ci_auc'][0]:+.5f}, {cmp_res['ci_auc'][1]:+.5f}]"
              f"  →  {'显著' if cmp_res['significant'] else '不显著'}")
        n_big = int((cmp_res['dual']['分歧方向'] != '基本一致').sum())
        print(f"     · 分歧样本 {n_big:,} 条"
              f"（{_pct(n_big / len(cmp_res['dual']), 2)}）")
    else:
        print("     · 未执行双模型对比（缺少评分卡对象）")

    print(f"""
  4. 校准与稳定性
     · 平均预测 PD = {eval_res['mean_pd']:.4%} vs 实际违约率 {eval_res['actual']:.4%}
       （偏差 {eval_res['mean_pd'] - eval_res['actual']:+.4%}）
     · PD 分布 PSI（训练集 vs 内部测试集）= {eval_res['psi']:.5f}

  5. 特征重要度（gain 前三：{top3}）
     · 重要度只有大小、没有方向；方向留给第五部分的 SHAP + ALE

  6. 成本敏感（选项 10）
""")
    if cost_res is not None:
        _dep = cost_res['deploy']
        _row = _dep[_dep['成本比c'] == cost_res['c_main']].iloc[0]
        print(f"     · c = {cost_res['c_main']}:1（参考口径）时，部署口径下的成本："
              f"XGBoost {_row['XGB成本/千人']:.1f} vs 评分卡 {_row['卡成本/千人']:.1f}/千人"
              f"（Δ {_row['Δ成本(XGB-卡)']:+.1f}）")
        print(f"     · 现行 KS 阈值 {cost_res['thr_xgb_current']:.6f} 不是成本最优；"
              f"按成本重选后 XGBoost 阈值为 {cost_res['deploy_thr_xgb']:.6f}")
        if cost_res.get('crossover_c') is not None:
            print(f"     · 排名翻转点：c ≈ {cost_res['crossover_c']:.1f}"
                  f"（低于它评分卡更省，高于它 XGBoost 更省）")
        else:
            print("     · c ∈ [1, 200] 内排名不变（同一模型始终更省）")
    else:
        print("     · 未执行（运行选项 10 可得到成本—阈值曲线、最优阈值与 Δcost 置信区间）")

    print(f"""
  7. 与第五部分的衔接（解释性）
     · 第五部分以本部分的 gain 排序为"重要性基准"，以第三部分 OLS(M3) 系数为"方向基准"；
     · 重点解释对象：gain 前 5 名 + 双模型分歧样本 + 三个共线逾期变量（SHAP 会摊薄其贡献）；
     · 不一致处由 ALE 仲裁，并记录仲裁结论。

  8. 与第八部分的衔接（决策）
     · 融合输入已备好：data/credit_valid_xgb_scored.csv 与
       tables/table_dual_model_valid.csv（XGB_PD、评分卡PD、评分卡分数、PD差、分歧方向、真实标签）；
     · 分歧方向按 PD 差定义（XGB_PD − 评分卡PD）：PD 更高 = "XGB 更保守"。
       逐样本的 'PD差(XGB-评分卡)' 列可直接用于第八部分的策略设计；
     · 分歧样本的实际违约率更靠近 XGBoost 的 PD（见选项 6 的校准误差列），
       因此**不要**把"双模型不一致"做成"转人工"；应把分歧率当作评分卡失效指示器；
     · 阈值不要直接沿用本部分的 cutoff_pd：选项 10 已给出按成本选的部署阈值
       （训练集选、测试集评，记录在 pkl 的 cost 字段），第八部分应在此基础上按真实 EAD/LGD 复核；
     · 上线后按月监控：PD 分布 PSI、缺失率漂移（第三部分选项 10 的基准）、
       以及"双模型分歧率"——分歧率突增通常意味着客群或采集方式变了。
""")


# ─────────────────── 主函数 ───────────────────

def main():
    """主函数：交互菜单（各选项共享计算结果，按需自动补算前置步骤）"""
    print("\n" + "=" * 60)
    print("   第四部分：机器学习模型")
    print("   XGBoost + 交叉验证 + KS/AUC/PSI")
    print("=" * 60)
    print("项目：信用风控双模型框架（XGBoost 预测评分 + 倾向得分加权因果推断）")
    print("数据：output/exploratory analysis/data/ 下的三个建模数据集（第二部分导出）")
    print("基线：output/econometric baseline/data/scorecard_objects.pkl（第三部分导出）")
    print("输出：output/machine learning/ 下的 figs / tables / data")
    print(f"纪律：内部测试集只在选项 5 评估一次；早停/校准/阈值均取自训练集内部"
          f"（嵌套 {_pct(NESTED_VALID_RATIO, 0)}，seed = {SEED}）")

    df_train, df_valid, df_test = load_data()
    card_obj, card_path = load_scorecard()
    state = {'train': df_train, 'valid': df_valid, 'test': df_test, 'card': card_obj,
             'baseline': None, 'tuning': None, 'fit': None, 'eval': None,
             'cmp': None, 'imp': None, 'cost': None}

    def ensure_tuning():
        if state['tuning'] is None:
            print("\n[提示] 尚未完成超参数搜索，正在先生成（过程输出已折叠，耗时较长）……")
            with P2.quiet():
                state['tuning'] = tune_hyperparams(
                    df_train, base_auc=(float(state['card']['metrics']['valid_auc'])
                                        if state['card'] is not None else None))
        return state['tuning']

    def ensure_fit():
        if state['fit'] is None:
            # 先让 ensure_tuning 自己打印提示、自己静默其计算，再执行本步：
            # 若把它放进下面的 quiet 块，调参那一步的进度提示会被一并吞掉，
            # 而调参恰恰是最慢的一步，用户会看到"正在拟合"却长时间无输出。
            best = ensure_tuning()['best_params']
            print("\n[提示] 尚未拟合最终模型，正在先生成（过程输出已折叠）……")
            with P2.quiet():
                state['fit'] = fit_final_model(df_train, best,
                                                tuning_info=state['tuning'])
        return state['fit']

    def ensure_eval():
        if state['eval'] is None:
            print("\n[提示] 尚未做内部测试集评估，正在先生成（过程输出已折叠）……")
            with P2.quiet():
                state['eval'] = evaluate_model(ensure_fit(), state['card'], df_train, df_valid)
        return state['eval']

    def ensure_cmp():
        if state['cmp'] is None:
            print("\n[提示] 尚未做双模型对比，正在先生成（过程输出已折叠）……")
            with P2.quiet():
                state['cmp'] = compare_models(ensure_fit(), ensure_eval(), state['card'],
                                              df_train, df_valid)
        return state['cmp']

    def ensure_imp():
        if state['imp'] is None:
            print("\n[提示] 尚未计算特征重要度，正在先生成（过程输出已折叠）……")
            with P2.quiet():
                state['imp'] = show_importance(ensure_fit(), df_train)
        return state['imp']

    def ensure_cost():
        if state['cost'] is None:
            print("\n[提示] 尚未做成本敏感评估，正在先生成（过程输出已折叠）……")
            with P2.quiet():
                state['cost'] = cost_analysis(ensure_fit(), ensure_eval(), state['card'],
                                              df_train, df_valid, verbose=False)
        return state['cost']

    while True:
        print("\n" + "-" * 58)
        print("请选择功能：")
        print("  0 - 数据与上游基线概览（划分 / 基线锚点 / 分析边界）")
        print("  1 - 特征清单与工程口径（保留缺失 / 标志位筛选规则）")
        print("  2 - 基线复算：由 pkl 复现评分卡 PD 与 AUC/KS（同口径校验）")
        print("  3 - 超参数搜索（RandomizedSearchCV + 分层 K 折，仅训练集）")
        print("  4 - 最终模型拟合（嵌套验证集早停 + isotonic 校准）")
        print("  5 - 内部测试集一次性评估（AUC/KS/Lift/混淆矩阵/校准/PSI）")
        print("  6 - 双模型对比（配对 bootstrap ΔAUC/ΔKS + 分歧样本清单）")
        print("  7 - 特征重要度与方向交接（gain/cover/weight）")
        print("  8 - 导出模型对象与预测结果")
        print("  9 - 输出完整结论摘要")
        print("  10 - 成本敏感评估（FN/FP 代价、成本最优阈值、固定容量、Δcost 显著性）")
        print("  a - 依次运行全部选项（0→10，超参数搜索耗时较长）")
        print("  q - 退出程序")
        print("-" * 58)

        choice = input("请输入选项 (0-10/a/q): ").strip().lower()

        if choice == '0':
            show_overview(df_train, df_valid, df_test, state['card'])
        elif choice == '1':
            show_feature_spec(df_train)
        elif choice == '2':
            state['baseline'] = show_baseline(state['card'], df_train, df_valid)
        elif choice == '3':
            show_overview(df_train, df_valid, df_test, state['card'])
            state['tuning'] = tune_hyperparams(
                df_train, base_auc=(float(state['card']['metrics']['valid_auc'])
                                    if state['card'] is not None else None))
        elif choice == '4':
            state['fit'] = fit_final_model(df_train, ensure_tuning()['best_params'],
                                            tuning_info=state['tuning'])
        elif choice == '5':
            state['eval'] = evaluate_model(ensure_fit(), state['card'], df_train, df_valid)
        elif choice == '6':
            state['cmp'] = compare_models(ensure_fit(), ensure_eval(), state['card'],
                                          df_train, df_valid)
        elif choice == '7':
            state['imp'] = show_importance(ensure_fit(), df_train)
        elif choice == '8':
            export_artifacts(ensure_fit(), ensure_eval(), state['cmp'], ensure_imp(),
                             state['card'], df_train, df_valid, df_test, state['cost'])
        elif choice == '9':
            show_summary(ensure_fit(), ensure_eval(), state['cmp'], ensure_imp(), state['card'],
                         state['cost'])
        elif choice == '10':
            state['cost'] = cost_analysis(ensure_fit(), ensure_eval(), state['card'],
                                          df_train, df_valid)
        elif choice == 'a':
            show_overview(df_train, df_valid, df_test, state['card'])
            show_feature_spec(df_train)
            state['baseline'] = show_baseline(state['card'], df_train, df_valid)
            state['tuning'] = tune_hyperparams(
                df_train, base_auc=(float(state['card']['metrics']['valid_auc'])
                                    if state['card'] is not None else None))
            state['fit'] = fit_final_model(df_train, state['tuning']['best_params'],
                                            tuning_info=state['tuning'])
            state['eval'] = evaluate_model(state['fit'], state['card'], df_train, df_valid)
            state['cmp'] = compare_models(state['fit'], state['eval'], state['card'],
                                          df_train, df_valid)
            state['imp'] = show_importance(state['fit'], df_train)
            state['cost'] = cost_analysis(state['fit'], state['eval'], state['card'],
                                          df_train, df_valid)
            export_artifacts(state['fit'], state['eval'], state['cmp'], state['imp'],
                             state['card'], df_train, df_valid, df_test, state['cost'])
            show_summary(state['fit'], state['eval'], state['cmp'], state['imp'], state['card'],
                         state['cost'])
        elif choice == 'q':
            print("\n程序已退出。")
            break
        else:
            print("输入无效，请重新输入 (0-10/a/q)")


if __name__ == "__main__":
    main()
