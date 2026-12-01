# -*- coding: utf-8 -*-
"""
═══════════════════════════════════════════════════════════════════════════════
PyTorch 信用风控模型 · 详细注释版（逐行等价于 "deep learning experiment.py"）
═══════════════════════════════════════════════════════════════════════════════

这份文件是什么
--------------
同一份代码，加满了注释。除注释外，逻辑与可运行版**逐行等价**：跑出来仍是
AUC 0.8592 / KS 0.5630 / ΔAUC −0.0063。所以你可以把它当"带解说的源码"读，
也可以直接运行对照。

怎么读（建议按这个顺序，每站 10~20 分钟）
------------------------------------------
  站 1  常量与配置      —— 所有"为什么是这个数"的答案都在这里
  站 2  评估指标        —— 先学会量，再学建模；这里是 AUC/KS/PSI/成本/ bootstrap
  站 3  特征工程        —— 表格数据进网络前必须回答：一个数怎么变成一个向量
  站 4  模型结构        —— Embedding + MLP 的每一步 shape 变化
  站 5  训练循环        —— forward / loss / backward / step 四步，以及三个易错点
  站 6  早停与选型      —— 网络不负责"选自己"，这一站讲怎么选、为什么这么选
  站 7  日志工具        —— TensorBoard 记录什么、为什么单线程、为什么日志不能中断训练
  站 8  校准与评估      —— raw 概率为什么不能直接用，isotonic 在修什么；三模型怎么比

你已有的知识 → 这份代码的对应关系
----------------------------------
  sklearn 的 fit/predict      →  nn.Module 的 forward + 手写训练循环
  XGBoost 的 n_estimators     →  epoch 数（但它是"早停选出来的"，不是拍脑袋）
  XGBoost 的 max_depth        →  hidden 层宽与层数 + dropout + weight_decay
  缺失值原生处理              →  网络没有这个能力，必须"中位数填充 + 缺失指示位"
  分箱 WoE                    →  计数变量的"分桶 Embedding"（同一件事的两种做法）
  AUC 0.8655（树）            →  这一份要回答：0.8592 是"没调好"还是"到顶了"

一句话主线
----------
树模型直接对原始数值做"轴对齐分裂"；神经网络先把每列变成一个**可学习的向量**，
再在向量空间里做**稠密线性组合 + 非线性**。所以网络多出来的不是"非线性"
（树也有），而是"表示学习"。这份数据上表示学习没换来 AUC——这正是结论。

运行
----
    python "deep learning experiment_annotated.py"
    python "deep learning experiment_annotated.py" --skip-sweep   # 约 1 分钟，跳过 7 组选型
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════════════════
# 站 1｜常量与配置：每个数字为什么是这个数
# ══════════════════════════════════════════════════════════════════════════════
#
# 读代码时先看常量，能省掉一半疑问。下面每个常量后面都写了"为什么不换"。
#
# 知识点：超参数（hyperparameter）与参数（parameter）的区别
#   参数      = 网络自己学出来的（W、b、Embedding 表、BN 的 γ/β）
#   超参数    = 你定的（层宽、dropout、lr、epoch、batch）
#   这份代码里，超参数全部集中在 CONFIGS 与站 1 的常量里，参数全在 model.parameters()。
#
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
PART2_DATA = os.path.join(OUTPUT_DIR, "exploratory analysis", "data")
PART4_DATA = os.path.join(OUTPUT_DIR, "machine learning", "data")
SCRIPT_OUT = os.path.join(OUTPUT_DIR, "deep learning")
TABLE_DIR = os.path.join(SCRIPT_OUT, "tables")
DATA_DIR = os.path.join(SCRIPT_OUT, "data")
RUNS_DIR = os.path.join(SCRIPT_OUT, "runs")
RUNTIME_ARCHIVE = os.path.join(SCRIPT_OUT, "runs_archive")   # 旧实验归档处，不进 TensorBoard

TARGET = "SeriousDlqin2yrs"

# SEED 为什么必须固定：网络初始化、dropout 掩码、batch 顺序都随机。
# 不固定种子，两次跑出来的 AUC 能差 0.002~0.005 —— 比模型之间的真实差距还大。
SEED = 42

# 嵌套验证集比例 15%：既要够大（15,750 条、1,053 个正例）让 AUC 的抽样误差
# 足够小，又不能太大（否则拟合集只剩 85%，浪费样本）。这是经验折中，不是定理。
NESTED_RATIO = 0.15

# MAX_EPOCHS = 30：上限，不是实际训练轮数。实际轮数由早停决定（本次 15 轮见顶、23 轮停）。
# 为什么不是 100：学习率调度（OneCycle）要在"总步数"上走完一个完整的升降，
# 上限越大，每个 epoch 的学习率变化越平缓，30 轮足够走完一个 cycle。
MAX_EPOCHS = 30

# PATIENCE = 8：连续 8 个 epoch 验证 AUC 没有创新高就停。
# 为什么不是 3：验证集只有 1.5 万条，AUC 的抖动大约 ±0.002，
# 连续 3 轮不涨很可能只是噪声；8 轮才比较像"真的不再涨"。
PATIENCE = 8

# BATCH = 2048：89,250 条拟合集 → 每 epoch 约 44 个 step。
# 太小（如 32）：CPU 上慢、BN 统计噪声大、梯度抖；
# 太大（如 8192）：每 epoch 只有 11 步，30 轮才 330 次参数更新，学不动。
BATCH = 2048

# bootstrap 次数：1000 次足够让 2.5%/97.5% 分位数稳定；再往上收益很小。
N_BOOT = 1000

# 成本比 c 的网格：c=1 表示"漏放一个坏客户"和"误拒一个好客户"代价相同；
# c=10 是风控常见量级（EAD×LGD 远大于单笔利润）。取 8 个档位是为了看趋势，不是挑一个好看的。
COST_GRID = (1, 2, 3, 5, 10, 20, 40, 100)

# 固定容量对比：28.05% 是第四部分 KS 阈值对应的拒绝率。
# 同容量比"误拒/漏放"才是干净的模型对比——否则比的是"谁阈值定得更松"。
FIXED_REJECT = 0.2805

# 三组特征列。注意：这 13 个与第四部分 XGBoost 的入模特征完全一致，
# 这是"同信息、不同表示"的前提，否则两个模型不可比。
CONT_COLS = ["RevolvingUtilizationOfUnsecuredLines", "age", "DebtRatio", "MonthlyIncome"]
COUNT_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberRealEstateLoansOrLines",
    "NumberOfDependents",
]
FLAG_COLS = ["late_special_flag", "RU_over_limit_flag", "DebtRatio_unreliable_flag"]

N_COUNT, N_FLAG = len(COUNT_COLS), len(FLAG_COLS)   # 6 个计数列、3 个标志列

# 7 个候选配置。注意这里的三个维度是分开扫的：
#   容量（hidden）｜正则（dropout / wd）｜表示（emb）｜优化（lr）
# 为什么只放 7 个：每多一个候选，"在验证集上挑最高分"的乐观偏差就多一分；
# 而验证集只有 1.5 万条，排名本身不可靠（见站 6 的一标准误规则）。
CONFIGS = [
    {"name": "mlp-256x2", "kind": "mlp", "hidden": (256, 128, 64), "dropout": 0.25, "emb": 12, "lr": 2e-3, "wd": 1e-4},
    {"name": "mlp-128x2", "kind": "mlp", "hidden": (128, 64), "dropout": 0.25, "emb": 8, "lr": 2e-3, "wd": 1e-4},
    {"name": "mlp-512", "kind": "mlp", "hidden": (512, 256, 128), "dropout": 0.3, "emb": 16, "lr": 1e-3, "wd": 1e-4},
    {"name": "mlp-256x3-wide", "kind": "mlp", "hidden": (256, 256, 256), "dropout": 0.4, "emb": 16, "lr": 2e-3, "wd": 1e-3},
    {"name": "mlp-64-shallow", "kind": "mlp", "hidden": (64, 32), "dropout": 0.1, "emb": 6, "lr": 2e-3, "wd": 1e-4},
    {"name": "mlp-256-drop0.1", "kind": "mlp", "hidden": (256, 128, 64), "dropout": 0.1, "emb": 12, "lr": 1e-3, "wd": 1e-5},
    {"name": "ft-transformer", "kind": "ft", "hidden": (128, 64), "dropout": 0.2, "emb": 32, "lr": 1e-3, "wd": 1e-4,
     "n_layers": 2, "n_heads": 4},
]

DEFAULT_CFG = CONFIGS[0]   # --skip-sweep 时用它，只用于冒烟测试，不是最终配置


# ══════════════════════════════════════════════════════════════════════════════
# 站 2｜评估指标：先学"怎么量"，再学"怎么建"
# ══════════════════════════════════════════════════════════════════════════════
#
# 这一站全是纯 numpy/pandas，没有一行 PyTorch。原因：一个模型好不好，
# 取决于你用什么尺子量。尺子写错，后面训得再好也是错的。
#
# 知识点：为什么不用 accuracy
#   违约率 6.68%，全预测"不违约"就有 93.32% 准确率，但漏掉所有坏客户。
#   所以用 AUC / KS 这类只看"排序"的指标，再用 Brier 看"概率准不准"。
#
def auc(y, p):
    """AUC = 随机取一个好客户和一个坏客户，坏客户分数更高的概率。

    为什么它是"阈值无关"的：它把所有可能的切分点都考虑了一遍，
    等价于 ROC 曲线下面积。所以换阈值不会改变 AUC。
    这在风控里很重要：AUC 高不等于"选对阈值能赚钱"（那是站 2 末尾的成本口径）。
    """
    return float(roc_auc_score(y, p))


def ks_stat(y, p):
    """KS = max |坏客户累计占比 − 好客户累计占比|，按分数从高到低排序后逐点算。

    直觉：如果模型完美，分数最高的那一撮全是坏客户，两条累计曲线会拉得最开。
    风控习惯用 KS 汇报（0.4~0.6 算良好），AUC 和它的关系是 Gini = 2*AUC − 1，
    但 KS 对"头部"更敏感，AUC 对整体更敏感，两个都报才完整。
    """
    df = pd.DataFrame({"y": y, "p": p}).sort_values("p", ascending=False)
    bad = df["y"].cumsum() / max(df["y"].sum(), 1)
    good = (1 - df["y"]).cumsum() / max((1 - df["y"]).sum(), 1)
    return float(np.max(np.abs(bad - good)))


def psi(base, cur, bins=10):
    """PSI（Population Stability Index）：训练集分布 vs 测试集分布差多少。

    PSI = Σ (实际占比 − 基准占比) × ln(实际占比 / 基准占比)
    < 0.1 基本稳定，0.1~0.25 需关注，> 0.25 明显漂移。
    它衡量的**不是**模型好坏，而是"这份数据还长得像不像训练时那份"。
    """
    qs = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
    b = np.clip(np.digitize(base, qs[1:-1]), 0, len(qs) - 2)
    c = np.clip(np.digitize(cur, qs[1:-1]), 0, len(qs) - 2)
    out = 0.0
    for k in range(len(qs) - 1):
        pb, pc = max(np.mean(b == k), 1e-6), max(np.mean(c == k), 1e-6)
        out += (pc - pb) * np.log(pc / pb)
    return float(out)


def cost_at(y, p, thr, c):
    """给定阈值下的成本（单位：1 = 一次误拒），按每千人报告。

    约定：坏客户是正类（y=1）。
      p >= thr → 拒绝。拒绝一个好人 = 误拒（FN 记账，成本 1）
      放过一个坏人           = 漏放（FP 记账，成本 c）
    所以总成本 = c·漏放 + 1·误拒，再除以样本数 ×1000。
    c 的物理含义：EAD×LGD / 单笔边际利润，即"放过一个坏人相当于几次误拒"。
    """
    rej = p >= thr
    fn = int(np.sum(rej & (y == 0)))    # 被拒的好人
    fp = int(np.sum(~rej & (y == 1)))   # 被放过的坏人
    return (c * fp + fn) / len(y) * 1000.0


def thr_at_rate(p, reject_rate):
    """按目标拒绝率反推阈值（分位数）。用于"固定容量"对比。"""
    return float(np.quantile(p, 1 - reject_rate))


def best_thr_by_cost(y, p, c):
    """在候选阈值里找成本最低的那个。

    注意：这个函数只在**训练集**上调用（见站 8 的部署口径），
    绝不在内部测试集上选阈值——那是信息泄露。
    解析解：PD 已校准时，最优阈值 = 1/(1+c)；这里用网格搜索是为了不依赖校准的完美性。
    """
    grid = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 400)))
    costs = np.array([cost_at(y, p, t, c) for t in grid])
    return float(grid[int(np.argmin(costs))])


def paired_bootstrap(y, p_list, n_boot=N_BOOT, seed=SEED):
    """配对 bootstrap：同一批重抽样索引下，同时算多个模型的 AUC，再取差值分布。

    为什么必须"配对"：
      两个模型在同一批 45,000 条样本上评分，它们的误差高度相关。
      若各自独立重抽样，差值方差会被高估，置信区间变宽、检不出真实差异。
      用同一组索引，差值只反映"同一批人身上两个模型谁排得更好"，方差小得多。

    为什么用 bootstrap 而不是只看 AUC 差：
      0.0063 的差距，可能在抽样误差范围内。置信区间不跨 0，才叫"显著"。
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    aucs = np.full((n_boot, len(p_list)), np.nan)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.min() == yb.max():        # 极端重抽样里只有一类，AUC 无定义，跳过
            continue
        for k, p in enumerate(p_list):
            aucs[b, k] = roc_auc_score(yb, np.asarray(p)[idx])
    out = {}
    for i in range(len(p_list)):
        for j in range(i + 1, len(p_list)):
            d = aucs[:, i] - aucs[:, j]
            d = d[~np.isnan(d)]
            out[(i, j)] = {
                "delta": float(np.mean(d)),
                "ci_low": float(np.quantile(d, 0.025)),
                "ci_high": float(np.quantile(d, 0.975)),
                "p_le_0": float(np.mean(d <= 0)),   # 差值 ≤ 0 的比例，类似单侧 p 值
                "n_boot": int(len(d)),
            }
    return out


def cost_bootstrap(y, p_a, p_b, thr_a, thr_b, c, n_boot=300, seed=SEED):
    """成本差的配对 bootstrap。同容量对比时用：Δ成本 = DL − XGB。

    成本是非线性统计量（阈值固定、样本重抽后成本会抖），没有解析方差，
    所以这里同样用重抽样。
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    d = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        d[b] = cost_at(yb, np.asarray(p_a)[idx], thr_a, c) - cost_at(
            yb, np.asarray(p_b)[idx], thr_b, c)
    return {"delta": float(d.mean()), "ci_low": float(np.quantile(d, 0.025)),
            "ci_high": float(np.quantile(d, 0.975))}


# ══════════════════════════════════════════════════════════════════════════════
# 站 3｜特征工程：一个数怎么变成一个向量
# ══════════════════════════════════════════════════════════════════════════════
#
# 这是"从 sklearn 思维切到深度学习思维"最难的一步，也是最容易白丢 0.005 AUC 的一步。
#
# 树模型：给你原始数值，它在分裂时自己找"额度使用率 > 0.87"这样的切点，
#         缺失值也有默认方向，所以 XGBoost 什么都不用预处理。
# 神经网络：第一层是矩阵乘法 wᵀx。它没有"切点"的概念，只能学线性组合，
#         所以你必须先决定：这一列**用什么数值进网络**。
#
# 三类列，三种处理：
#   连续列（ROI/年龄/负债率/收入）→ 分位数正态化，压长尾、统一尺度
#   计数列（逾期次数/账户数）      → 分桶成 Embedding（不假设 1 和 2 的距离 = 2 和 3）
#   标志列（3 个 0/1）             → 也走 Embedding（低基数类别）
#   缺失                           → 计数列有"缺失桶"，连续列只能"中位数 + 指示位"
#
# 知识点：为什么不用 one-hot？
#   one-hot 是"每个取值一个 22 维稀疏向量"，Embedding 是"每个取值一个 6 维稠密向量"。
#   数学上 Embedding 表 = one-hot 乘一个可学矩阵，即"让网络自己学一个更好的 one-hot"。
#   在 105,000 行、每个桶几千样本的量级，6 维足够，22 维反而浪费且难训。
#
def build_frames(df):
    """把原始表拆成三块：连续块、类别块、缺失指示块。

    返回：
        cont  DataFrame  4 列连续原始值（含 NaN，未填）
        cat   DataFrame  9 列整数（6 计数 + 3 标志），已分桶
        miss  DataFrame  2 列 0/1，标记"这个字段本来是空的"
    """
    cont = df[CONT_COLS].copy()

    # ── 计数列分桶：0..20 逐值成桶，>20 并入 20，缺失单独一桶 21 ──
    # 为什么截到 20：逾期 30 次以上几乎不再增加信息，而 96/98 是特殊编码，
    # 保留原值会让 Embedding 表被极少数样本撑大、且每个桶只有 1 个样本学不动。
    # 为什么缺失要有独立桶：缺失率 2.6%（受抚养人数），本身可能携带信息，
    # 直接填 0 会把"没填"和"确实 0 个"混为一谈（第三部分证明这俩方向不同）。
    cat = pd.DataFrame(index=df.index)
    for col in COUNT_COLS:
        v = pd.to_numeric(df[col], errors="coerce")
        cat[col] = v.fillna(21).clip(lower=0, upper=20).round().astype(int)

    # ── 标志列：0/1 二值，词表大小只有 2 ──
    for col in FLAG_COLS:
        cat[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(0, 1).astype(int)

    # ── 缺失指示位 ──
    # 为什么连续列的缺失要单独成列：
    #   中位数填充会把"收入未知"变成"收入 = 中位数"，模型再也分不出来。
    #   加一个 0/1 指示位，等于告诉网络"这个值是填出来的"。
    # 这是与树模型最大的差别：树模型天生能区分"缺失"和"中位数"，
    # 网络不能，必须手工把这信息补回去。
    miss = pd.DataFrame(index=df.index)
    miss["MonthlyIncome_missing"] = df["MonthlyIncome"].isna().astype(float)
    miss["NumberOfDependents_missing"] = df["NumberOfDependents"].isna().astype(float)
    return cont, cat, miss


class FeaturePipe:
    """连续列的变换器：中位数填充 + 分位数正态化，**只在训练集上 fit**。

    这是个"故意做成类"的小工具，目的只有一个：把 fit/transform 分开，
    让"只用训练集估计参数"这件事在代码结构上就不可能违反。

    知识点：数据泄露（leakage）
      如果在全量 15 万行上 fit QuantileTransformer，测试集的分位数信息
      就渗进了特征工程，评估会偏乐观。树模型的分箱切点也有同样问题，
      所以第三部分才规定"分箱只在 70% 训练集上估计"。
    """

    def __init__(self):
        # QuantileTransformer：把每个值换成"它在训练集里的分位数"，再映射到标准正态。
        # 效果：无论原始分布多偏（收入是典型的长尾），变换后都近似 N(0,1)。
        # 为什么不用 StandardScaler：标准化只压均值方差，长尾还在，
        # 极端值（收入 200 万）会把一个神经元的输入推到饱和区。
        self.qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                      subsample=200000, random_state=SEED)
        self.medians = None

    def fit(self, cont):
        # 中位数只在训练集上算，然后固定下来（transform 里复用）
        self.medians = cont.median()
        self.qt.fit(cont.fillna(self.medians))
        return self

    def transform(self, cont):
        # dtype=float32：PyTorch 默认 float32，用 float64 会在 tensor 转换时多一次拷贝，
        # 且矩阵乘法在 CPU 上 float32 快约 2 倍。
        return self.qt.transform(cont.fillna(self.medians)).astype(np.float32)


def make_arrays(df, pipe):
    """把 DataFrame 变成两个 numpy 数组，正好对应模型的两个输入。

    返回：
        xc    float32  B × 6   （4 个连续 + 2 个缺失指示）
        xcat  int64    B × 9   （6 个计数桶 + 3 个标志）
    """
    cont, cat, miss = build_frames(df)
    xc = np.hstack([pipe.transform(cont), miss.values.astype(np.float32)])
    return xc, cat.values.astype(np.int64)   # Embedding 的索引必须是 int64


# 9 个类别列的"词表大小"：6 个计数列各有 0..21 共 22 个取值；3 个标志列各 2 个。
# 为什么单独拎出来：nn.Embedding(num_embeddings=22, embedding_dim=d) 第一个参数就是它。
VOCAB = [22] * N_COUNT + [2] * N_FLAG


# ══════════════════════════════════════════════════════════════════════════════
# 站 4｜模型结构：从 9 个整数 + 6 个浮点数，到 1 个 logit
# ══════════════════════════════════════════════════════════════════════════════
#
# 先记住这张 shape 表（B = batch size = 2048，emb 以最终选中的 6 为例）：
#
#   xcat                B × 9
#   ├─ 每个 Embedding    B × 6      （9 个拼起来 B × 54）
#   xc                  B × 6
#   concat              B × 60
#   Linear(60 → 64)     B × 64
#   BatchNorm + GELU + Dropout
#   Linear(64 → 32)     B × 32
#   BatchNorm + GELU + Dropout
#   Linear(32 → 1)      B × 1  → squeeze(-1) → B
#
# 参数量（为什么是 7,229）：
#   Embedding  6×22×6 + 3×2×6 = 828
#   Linear1    60×64 + 64     = 3,904
#   BN1        64×2（γ,β）    = 128   （另有两个 buffer：running_mean/var，也算进 n_params）
#   Linear2    64×32 + 32     = 2,080
#   BN2        32×2           = 64
#   Linear3    32×1 + 1       = 33
#   合计 7,037 个可学参数 + 192 个 BN buffer = 7,229
#   对比：XGBoost 293 棵树，约 1.5 万个叶子 —— 参数量根本不是一个量级。
#   这也解释了结论：这个任务的信息量，7 千参数就吃满了。
#
# 知识点：为什么最后一层不接 sigmoid？
#   因为损失函数用的是 BCEWithLogitsLoss，它内部会把 logit 过一遍 sigmoid
#   并用 log-sum-exp 技巧算交叉熵，数值上比 "sigmoid + BCELoss" 稳定得多。
#   如果这里再手动 sigmoid，等于算了两遍，梯度会变小、训练变慢。
#
def build_model(torch, nn, kind, cfg, n_cont):
    """按配置搭一个网络。

    为什么把 torch/nn 当参数传进来：
      这个文件在没有装 torch 的机器上也要能被 import（比如只跑指标函数做对账），
      所以 torch 采用"用到才 import"，而不是文件顶部 import。
      真实项目里可以直接顶部 import torch，这里保留是为了跑通两种环境。
    """
    vocab = VOCAB
    emb = cfg["emb"]

    class TabMLP(nn.Module):
        """Embedding-MLP：本次的主结构。"""

        def __init__(self):
            super().__init__()
            # ModuleList 而不是普通 list：只有注册进 Module 的模块，
            # 参数才会出现在 model.parameters()、才会被 .to(device)、.state_dict() 管到。
            # 用普通 list 装 Embedding 是最常见的"参数没更新"事故来源。
            self.embs = nn.ModuleList([nn.Embedding(v, emb) for v in vocab])

            # 输入维度 = 9 个类别 × emb + 连续块宽度
            prev = emb * len(vocab) + n_cont
            layers = []
            for h in cfg["hidden"]:
                layers += [
                    nn.Linear(prev, h),      # 线性变换：h = Wx + b
                    nn.BatchNorm1d(h),       # 按 batch 统计量归一化 → 训练更稳、可用更大 lr
                    nn.GELU(),               # 平滑版 ReLU，负半轴不完全为 0，梯度更顺
                    nn.Dropout(cfg["dropout"]),  # 训练时随机置 0，防过拟合；eval 时自动关闭
                ]
                prev = h
            layers += [nn.Linear(prev, 1)]   # 输出 1 个 logit，不接 sigmoid（见上面知识点）
            # nn.Sequential 只是一个"按顺序调用"的容器，没有魔法；
            # 写 Sequential 还是手写 forward，取决于中间要不要分支（FT 版就有分支）。
            self.net = nn.Sequential(*layers)

        def forward(self, xc, xcat):
            # xcat[:, i] 取第 i 列 → 形状 B；查表后变成 B × emb。
            # 这一行等价于 sklearn 里的 "把第 i 列做 one-hot 再乘一个可学矩阵"。
            e = [emb_(xcat[:, i]) for i, emb_ in enumerate(self.embs)]
            # dim=1 是特征维拼接：B×54 与 B×6 拼成 B×60
            return self.net(torch.cat(e + [xc], dim=1)).squeeze(-1)
            # squeeze(-1)：B×1 → B，因为 BCEWithLogits 要求 pred 与 target 同形状

    class FTTransformer(nn.Module):
        """FT-Transformer：把每列当一个 token，用自注意力学列与列的交互。

        它是本文件的"对照组"：如果只有 MLP 输给 XGBoost，读者会怀疑
        "是不是网络结构太简单"。加一个更强的结构，才能说"不是结构的问题"。
        注意：这个配置没有调参，AUC 0.8205，只能当旁证，不能当"注意力机制不行"的证据。
        """

        def __init__(self):
            super().__init__()
            self.embs = nn.ModuleList([nn.Embedding(v, emb) for v in vocab])
            # 连续列变成 token：每个标量乘一个可学向量（1 → emb 的线性层）
            self.cont_proj = nn.Linear(1, emb)
            # CLS token：一个可学的"汇总位"，最后用它做分类（BERT 的做法）
            self.cls = nn.Parameter(torch.zeros(1, 1, emb))
            layer = nn.TransformerEncoderLayer(
                d_model=emb, nhead=cfg["n_heads"], dim_feedforward=emb * 4,
                dropout=cfg["dropout"], activation="gelu", batch_first=True,
                norm_first=True)   # Pre-LN：先归一化再注意力，深层更稳
            self.encoder = nn.TransformerEncoder(layer, num_layers=cfg["n_layers"])
            self.head = nn.Sequential(nn.LayerNorm(emb), nn.Linear(emb, cfg["hidden"][0]),
                                      nn.GELU(), nn.Dropout(cfg["dropout"]),
                                      nn.Linear(cfg["hidden"][0], 1))

        def forward(self, xc, xcat):
            e = [emb_(xcat[:, i]) for i, emb_ in enumerate(self.embs)]
            tokens = torch.stack(e, dim=1)                     # B × 9 × emb
            cont_tok = self.cont_proj(xc.unsqueeze(-1))        # B × 6 × emb
            tokens = torch.cat([tokens, cont_tok], dim=1)      # B × 15 × emb
            cls = self.cls.expand(tokens.size(0), -1, -1)      # 1×1×emb → B×1×emb
            z = self.encoder(torch.cat([cls, tokens], dim=1))[:, 0]   # 取 CLS 位
            return self.head(z).squeeze(-1)

    return TabMLP() if kind == "mlp" else FTTransformer()


# ══════════════════════════════════════════════════════════════════════════════
# 站 5｜训练循环：一个 epoch 里到底发生了什么
# ══════════════════════════════════════════════════════════════════════════════
#
# PyTorch 的训练循环永远是这五步，背下来比记 API 有用：
#
#   1. opt.zero_grad()        清掉上一步的梯度（否则会累加）
#   2. pred = model(x)        前向：算 logit
#   3. loss = loss_fn(pred, y) 算损失
#   4. loss.backward()        反向：自动求每个参数的梯度（autograd）
#   5. opt.step()             用梯度更新参数
#
# 再加上两个"模式开关"：
#   model.train()  训练模式：Dropout 生效、BN 用当前 batch 的均值方差
#   model.eval()   评估模式：Dropout 关闭、BN 用训练时累计的 running stats
# 忘了切模式，是"训练时 AUC 很好、测试时崩"的头号原因。
#
# 知识点：为什么要"打乱"（randperm）
#   如果按 Id 顺序喂，模型会先看到一大批"某类客户"，梯度方向有系统性偏差；
#   打乱后每个 batch 近似是总体的随机样本，SGD 的梯度才是无偏估计。
#   本文件没有用 DataLoader，而是手动切片——在内存装得下（89,250×60 float32
#   约 21 MB）的场景，这样更简单、也没有 worker 带来的不确定性。
#
def _iterate(torch, model, opt, sched, loss_fn, xc, xcat, yt, epochs, steps_per_epoch,
             logger=None, tag="train", step=0, log_every=10):
    """跑若干 epoch 的参数更新，返回累计的 step 数（用于 TensorBoard 的横轴）。

    这是一个"纯训练"函数：不评估、不早停、不保存，只负责把参数往前推。
    把它单独拆出来，是因为 train_one（带早停）和 fit_full（全量重训）
    都要用它，只是调用方式不同。
    """
    for _ in range(epochs):
        model.train()                        # Dropout 开、BN 用 batch 统计
        perm = torch.randperm(len(yt))       # 每个 epoch 重新打乱一次
        for s in range(steps_per_epoch):
            idx = perm[s * BATCH:(s + 1) * BATCH]
            if len(idx) < 2:                 # BN 在 batch=1 时会报错，最后一批不足 2 个就丢
                continue

            opt.zero_grad()                  # ① 清梯度
            loss = loss_fn(model(xc[idx], xcat[idx]), yt[idx])   # ②③ 前向 + 损失
            loss.backward()                  # ④ 反向（autograd 自动算梯度）
            opt.step()                       # ⑤ 更新参数
            sched.step()                     # 学习率调度器按 **step** 走，不是按 epoch

            step += 1
            if logger is not None and step % log_every == 0:
                # loss.item() 把 0 维 tensor 取成 Python 浮点数；
                # 不取 item 直接存 tensor，会一直握着计算图，内存会涨。
                logger.scalar(f"{tag}/loss_step", float(loss.item()), step)
    return step


# ══════════════════════════════════════════════════════════════════════════════
# 站 6｜早停与选型：网络不负责"选自己"
# ══════════════════════════════════════════════════════════════════════════════
#
# 这一站是整份代码最像"风控"而不是"调参"的地方。
#
# 三个层次分清楚：
#   拟合集（89,250）  用来更新参数
#   嵌套验证集（15,750）用来：选 epoch 数、选配置、拟合校准器、选成本阈值
#   内部测试集（45,000）只用来：最后评一次
#
# 为什么"选 epoch"也算训练的一部分：
#   网络在第 15 轮时验证 AUC 最高，第 16 轮开始过拟合。
#   如果直接拿测试集去挑第几轮，测试集的信息就泄露了，
#   报告的 AUC 会系统性偏高 —— 这就是"早停必须在验证集上做"的原因。
#
def train_one(cfg, seed, Xc_fit, Xcat_fit, y_fit, Xc_val, Xcat_val, y_val, verbose=False,
              logger=None, tag="final"):
    """在拟合集上训练、在嵌套验证集上早停，返回 (最优模型, 最优记录, 每轮 AUC)。

    注意返回值里没有"第 15 轮的权重"——后面全量重训会从零再训一遍。
    早停在这里的作用只是"告诉我该训多少轮"，而不是"保存一个模型"。
    """
    import torch
    import torch.nn as nn

    # ── 可复现：固定所有随机源 ──
    torch.manual_seed(seed)   # 参数初始化 + dropout 掩码
    np.random.seed(seed)      # 如果中途用到 numpy 的随机
    torch.set_num_threads(1)  # 单线程：多线程下浮点求和顺序不同，结果会漂
                              # （第四部分用 XGBoost 时也踩过这个坑，见项目文档）

    model = build_model(torch, nn, cfg["kind"], cfg, Xc_fit.shape[1])

    # ── 数据一次性转成 tensor（全量在内存里，不反复转换）──
    # 注意 dtype：连续特征 float32，Embedding 索引必须 long(int64)，标签 float32
    xc = torch.tensor(Xc_fit, dtype=torch.float32)
    xcat = torch.tensor(Xcat_fit, dtype=torch.long)
    yt = torch.tensor(y_fit, dtype=torch.float32)
    vxc = torch.tensor(Xc_val, dtype=torch.float32)
    vxcat = torch.tensor(Xcat_val, dtype=torch.long)

    # ── 优化器：AdamW = Adam + 解耦权重衰减 ──
    # 为什么不用 SGD：小数据、小网络、无精细调参预算时，Adam 系收敛快得多。
    # 为什么是 AdamW 而不是 Adam：AdamW 的 weight_decay 不混进梯度，正则效果更干净。
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])

    n_steps = int(np.ceil(len(yt) / BATCH))

    # ── 学习率调度：OneCycle —— 先升后降，一个周期走完 ──
    # pct_start=0.3：前 30% 步数从 ~0 线性升到 max_lr（warmup），后 70% 余弦降到接近 0。
    # 为什么 warmup：一开始参数是随机的，梯度方向很乱，大 lr 会把模型带偏；
    # 为什么末尾要降到接近 0：训练后期用小步长"精修"，AUC 通常能再涨一点。
    # 易错点：total_steps 必须覆盖"整个训练会走多少步"，
    #         写错会导致 lr 在训练中途就被降到 0（欠拟合）或一直很高（震荡）。
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["lr"], total_steps=MAX_EPOCHS * n_steps, pct_start=0.3)

    # ── 损失：二分类交叉熵（自带 sigmoid，输入是 logit）──
    # 违约率 6.68%，这里**不加** pos_weight。原因：
    #   重加权会把 PD 整体抬高，与评分卡、XGBoost 的 PD 不再同尺度，
    #   后面对账、成本计算就全失效了。需要的保守性用校准解决，不用样本权重。
    loss_fn = nn.BCEWithLogitsLoss()

    best = {"auc": -1.0, "epoch": 0}
    hist = []
    step = 0
    for ep in range(1, MAX_EPOCHS + 1):
        step = _iterate(torch, model, opt, sched, loss_fn, xc, xcat, yt, 1, n_steps,
                        logger=logger, tag=tag, step=step)

        # ── 每轮结束在验证集上评估 ──
        model.eval()                      # 关 Dropout、BN 用 running stats
        with torch.no_grad():             # 评估不需要建计算图，省内存也更快
            pv = torch.sigmoid(model(vxc, vxcat)).numpy()   # logit → 概率
        a = roc_auc_score(y_val, pv)      # 只看排序，所以用原始概率即可
        hist.append(float(a))

        if a > best["auc"]:
            best = {"auc": float(a), "epoch": ep}

        if logger is not None:
            logger.scalar(f"{tag}/val_auc", float(a), ep)
            logger.scalar(f"{tag}/best_val_auc", best["auc"], ep)
            logger.scalar(f"{tag}/lr", float(sched.get_last_lr()[0]), ep)

        if verbose and (ep % 5 == 0 or ep == 1):
            print(f"      ep {ep:2d} val AUC {a:.6f} best {best['auc']:.6f}@{best['epoch']}")

        # ── 早停：连续 PATIENCE 轮没有刷新 best 就退出 ──
        if ep - best["epoch"] >= PATIENCE:
            break

    return model, best, hist


def fit_full(cfg, seed, Xc, Xcat, y, epochs, logger=None, tag="final_fit"):
    """用早停选出的轮数，在**全部** 105,000 条上从零重训一次。

    为什么不直接用 train_one 返回的权重：
      那份权重只见过 89,250 条（85% 的数据）。既然已经知道"训 15 轮最好"，
      就没必要再留 15% 做验证——用全部数据、训同样轮数，通常能多拿一点点。
      这与第四部分 XGBoost 的做法完全一致（先早停定树数，再用该树数全量重训）。

    为什么 seed+1：
      换一个初始化，避免"这一份权重恰好是早停那一份的复制"，
      也顺便验证结果对初始化不敏感。
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed + 1)
    torch.set_num_threads(1)
    model = build_model(torch, nn, cfg["kind"], cfg, Xc.shape[1])
    xc = torch.tensor(Xc, dtype=torch.float32)
    xcat = torch.tensor(Xcat, dtype=torch.long)
    yt = torch.tensor(y, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    n_steps = int(np.ceil(len(yt) / BATCH))
    # 这次 total_steps 只覆盖 epochs 轮，保证 lr 在这 15 轮里完整走完一个 cycle
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["lr"], total_steps=max(epochs * n_steps, 1), pct_start=0.3)
    loss_fn = nn.BCEWithLogitsLoss()
    _iterate(torch, model, opt, sched, loss_fn, xc, xcat, yt, epochs, n_steps,
             logger=logger, tag=tag)
    model.eval()
    return model


def predict(model, Xc, Xcat):
    """分批推理，返回概率（不是 logit）。

    为什么要分批：45,000 条一次性前向也能跑，但 8,192 一批更省内存，
    而且在真实场景里（百万级）必须分批。养成习惯。
    为什么这里要 sigmoid：模型的输出是 logit，业务要的是 PD（概率）。
    """
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xc), 8192):
            xc = torch.tensor(Xc[i:i + 8192], dtype=torch.float32)
            xcat = torch.tensor(Xcat[i:i + 8192], dtype=torch.long)
            out.append(torch.sigmoid(model(xc, xcat)).numpy())
    return np.concatenate(out)


def n_params(model):
    """统计参数量：state_dict 里所有浮点张量的元素数。

    注意它会把 BN 的 running_mean/running_var（buffer）也算进来，
    所以是 7,229 而不是可学参数 7,037。汇报时说清楚口径即可。
    """
    return int(sum(v.numel() for v in model.state_dict().values() if v.dtype.is_floating_point))


# ══════════════════════════════════════════════════════════════════════════════
# 站 7｜日志工具（放前面讲，因为主流程要用）
# ══════════════════════════════════════════════════════════════════════════════
#
# 为什么训练脚本要接 TensorBoard：
#   ① 早停是"看曲线做的决定"，没有曲线，报告里"第 15 轮最优"就只是记忆；
#   ② 7 个候选的曲线叠在一起，才能看出"它们统计上并列"这件事；
#   ③ 出了问题（loss 不降、AUC 抖）第一眼能定位，而不是猜。
#
# 记录什么、为什么：
#   scalar     每个 step 的 loss、每个 epoch 的 val AUC 与 lr —— 看趋势
#   histogram  PD 分布 —— 看校准有没有整体偏移（两堆分布是否重合）
#   pr_curve   精确率-召回率曲线 —— 不平衡数据下比 ROC 更有信息量
#   hparams    配置 → 指标的表格 —— 选型结果一屏看完
#
class TBLogger:
    """None-safe 的 SummaryWriter 包装。

    设计要点：**日志绝不能中断训练**。
      - 没装 tensorboard → 所有方法静默跳过；
      - add_hparams 报错（版本不兼容）→ 降级成文本，继续跑。
    这不是过度设计：tensorboard 2.16 与 numpy 2.x 就真的会在 add_hparams 里
    抛异常，那次直接把一轮 13 分钟的实验挂掉了。
    """

    def __init__(self, logdir):
        self.logdir = logdir
        self.w = None
        if not logdir:
            return
        # 延迟 import：让没装 tensorboard 的环境也能 import 本文件
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.w = SummaryWriter(logdir)
        except Exception as exc:  # noqa: BLE001
            print(f"    [TensorBoard] 未启用（{exc}），继续训练")

    def scalar(self, tag, value, step):
        if self.w:
            self.w.add_scalar(tag, value, step)

    def hist(self, values, tag, step=0):
        if self.w:
            self.w.add_histogram(tag, np.asarray(values), step)

    def pr(self, y, p):
        if self.w:
            self.w.add_pr_curve("valid/pr_curve", y, np.asarray(p))

    def hparams(self, hparam_dict, metric_dict, run_name=None):
        if not self.w:
            return
        try:
            self.w.add_hparams(hparam_dict, metric_dict, run_name=run_name)
        except Exception as exc:  # noqa: BLE001
            print(f"    [TensorBoard] add_hparams 降级为文本（{type(exc).__name__}）")
            self.w.add_text(f"hparams/{run_name}",
                            str({**hparam_dict, **metric_dict}), 0)

    def close(self):
        if self.w:
            self.w.close()


def _cfg_hparams(cfg):
    """把配置字典摊平成 hparams 面板能吃的标量/字符串。

    hparams 插件的限制：值只能是 str / bool / int / float，
    所以 tuple 形式的 hidden 要手动拼成 "256-128-64"。
    """
    return {
        "kind": cfg["kind"],
        "hidden": "-".join(str(h) for h in cfg["hidden"]),
        "dropout": cfg["dropout"],
        "emb": cfg["emb"],
        "lr": cfg["lr"],
        "wd": cfg["wd"],
    }


# ══════════════════════════════════════════════════════════════════════════════
# 站 8｜主流程：校准、一次性评估、三模型对照
# ══════════════════════════════════════════════════════════════════════════════
#
# 这一段是整个模块的"证据链"，按顺序做六件事：
#   ① 读数据 + 对账（先证明尺子和第四部分一样）
#   ② 切嵌套集、只在拟合子集上 fit 特征变换
#   ③ 7 个候选选型（一标准误规则）
#   ④ 早停定轮数 → 全量重训 → isotonic 校准
#   ⑤ 内部测试集评一次（AUC/KS/Gini/Brier/PSI）
#   ⑥ 三模型配对 bootstrap、同容量、成本、缺失鲁棒、种子稳定性
#
def main(skip_sweep=False, seeds=(42,)):
    # --skip-sweep 只用于冒烟测试：产物写进 smoke/ 子目录，绝不覆盖正式结果
    global TABLE_DIR, DATA_DIR, RUNS_DIR, RUNTIME_ARCHIVE
    if skip_sweep:
        TABLE_DIR = os.path.join(SCRIPT_OUT, "smoke", "tables")
        DATA_DIR = os.path.join(SCRIPT_OUT, "smoke", "data")
        RUNS_DIR = os.path.join(SCRIPT_OUT, "smoke", "runs")
        RUNTIME_ARCHIVE = os.path.join(SCRIPT_OUT, "smoke", "runs_archive")

    t0 = time.time()
    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    # ── ① 复用第四部分的产物：模型对象 + 已评分结果 ──
    # 为什么不自己重算 XGBoost：重算会有实现差异，两个模型就不在"同一把尺子"上了。
    with open(os.path.join(PART4_DATA, "xgb_objects.pkl"), "rb") as f:
        xgb_obj = pickle.load(f)
    feats = list(xgb_obj["features"])   # 13 个特征名，顺序即训练时的列顺序

    df_tr = pd.read_csv(os.path.join(PART2_DATA, "credit_train_model.csv"))    # 105,000
    df_va = pd.read_csv(os.path.join(PART2_DATA, "credit_valid_model.csv"))    # 45,000
    scored = pd.read_csv(os.path.join(PART4_DATA, "credit_valid_xgb_scored.csv"))

    # 断言两文件行序一致：后面要按位置直接取 p_xgb，错位会得到一堆假结论
    assert (df_va["Id"].values == scored["Id"].values).all(), "行序不一致"

    y_tr = df_tr[TARGET].values.astype(int)
    y_va = df_va[TARGET].values.astype(int)
    p_xgb = scored["XGB_PD"].values
    p_card = scored["评分卡PD"].values

    print(f"数据：训练 {len(df_tr)} / 内部测试 {len(df_va)}；特征 {len(feats)} 个")
    # 对账：复算出来的 AUC 必须与第四部分记录完全一致，否则说明数据或定义变了
    print(f"[对账] XGBoost AUC {auc(y_va, p_xgb):.6f}（第四部分记录 0.865488）"
          f"｜评分卡 AUC {auc(y_va, p_card):.6f}（0.851670）")

    # ── ② 嵌套切分 ──
    # stratify=y_tr：保证两个子集违约率一致（6.6838% vs 6.686%）
    # random_state 固定：每次切出来的都是同一批人
    idx_fit, idx_nest = train_test_split(
        np.arange(len(df_tr)), test_size=NESTED_RATIO, stratify=y_tr, random_state=SEED)
    print(f"\n[1] 嵌套切分：拟合 {len(idx_fit)} / 早停 {len(idx_nest)}")

    # 特征变换只在拟合子集上 fit（防泄露），再 transform 两个子集
    pipe_nest = FeaturePipe().fit(build_frames(df_tr.iloc[idx_fit])[0])
    Xc_fit, Xcat_fit = make_arrays(df_tr.iloc[idx_fit], pipe_nest)
    Xc_nest, Xcat_nest = make_arrays(df_tr.iloc[idx_nest], pipe_nest)
    y_fit, y_nest = y_tr[idx_fit], y_tr[idx_nest]

    # ── ③ 选型 ──
    # 一次实验 = 一个 run：固定写到 runs/latest；上一次的 latest 先归档，
    # 这样 TensorBoard 里不会越攒越多，历史也不会丢（归档目录不在 --logdir 下）。
    run_root = os.path.join(RUNS_DIR, "latest")
    if os.path.isdir(RUNS_DIR):
        olds = [d for d in os.listdir(RUNS_DIR) if os.path.isdir(os.path.join(RUNS_DIR, d))]
        if olds:
            os.makedirs(RUNTIME_ARCHIVE, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            for d in olds:
                shutil.move(os.path.join(RUNS_DIR, d), os.path.join(RUNTIME_ARCHIVE, f"{stamp}_{d}"))
    os.makedirs(run_root, exist_ok=True)
    lg_main = TBLogger(run_root)      # 全程唯一的 writer：sweep / final / baseline 都写进它
    print(f"\n[TensorBoard] 事件目录：{run_root}（旧实验已归档到 runs_archive/）")
    sweep = []
    if skip_sweep:
        chosen = DEFAULT_CFG
    else:
        print(f"\n[2] 架构 / 超参候选 {len(CONFIGS)} 个（只在嵌套验证集上比）")
        for cfg in CONFIGS:
            t1 = time.time()
            # 每个候选一个独立的事件子目录，曲线才能分开看
            _, best, _ = train_one(cfg, SEED, Xc_fit, Xcat_fit, y_fit,
                                   Xc_nest, Xcat_nest, y_nest,
                                   logger=lg_main, tag=f"sweep/{cfg['name']}")
            lg_main.scalar(f"sweep/{cfg['name']}/nested_auc", best["auc"], 0)
            sweep.append({"配置": cfg["name"], "结构": cfg["kind"],
                          "嵌套AUC": best["auc"], "最优epoch": best["epoch"],
                          "耗时s": round(time.time() - t1, 1)})
            print(f"    {cfg['name']:>16}  {cfg['kind']:<3} 嵌套AUC {best['auc']:.6f}"
                  f" @ {best['epoch']:2d} ep  ({time.time() - t1:.0f}s)")
        sdf = pd.DataFrame(sweep)
        sdf.to_csv(os.path.join(TABLE_DIR, "table_p9_sweep.csv"),
                   index=False, encoding="utf-8-sig")

        # ── 一标准误规则（1-SE rule）──
        # 做法：先取最高分，再减去"一个标准误"，落在这个范围内的都算并列。
        # 为什么：验证集只有 1.5 万条，AUC 的抽样误差约 ±0.002，
        #         7 个配置的分数差 0.001 完全可能是噪声。
        #         CV 第一名的"第一名"并不稳定，按简单优先更稳。
        # 诚实说明：这里的 se 用"候选间标准差 / √n"近似，是启发式，
        #         不是严格的嵌套 CV 标准误；正式版应在拟合集内做 5 折 CV。
        top = sdf.sort_values("嵌套AUC", ascending=False)
        se = float(top["嵌套AUC"].std(ddof=1) / np.sqrt(len(top)))
        thr = float(top["嵌套AUC"].max()) - se
        within = [c for c in CONFIGS
                  if float(sdf.loc[sdf["配置"] == c["name"], "嵌套AUC"].iloc[0]) >= thr]
        # 并列里取"参数量最小"的：sum(hidden)+emb 只是个便宜的复杂度代理
        chosen = min(within, key=lambda c: sum(c["hidden"]) + c["emb"])
        print(f"    一标准误阈值 {thr:.6f}，候选内 {len(within)} 个并列；取 {chosen['name']}")

        # HParams 面板：一张表看 7 个配置的选型结果
        hp = TBLogger(os.path.join(run_root, "hparams_sweep"))
        for row, cfg in zip(sweep, CONFIGS):
            hp.hparams(_cfg_hparams(cfg),
                       {"nested_auc": row["嵌套AUC"],
                        "best_epoch": row["最优epoch"],
                        "seconds": row["耗时s"]},
                       run_name=cfg["name"])
        hp.close()
    print(f"    最终配置：{chosen['name']} ({chosen['kind']})")

    # ── ④ 早停 → 全量重训 → 校准 ──
    print(f"\n[3] 早停 + 全量重训（seed={SEED}）")
    lg_final = lg_main
    t_fit = time.time()
    _, best, hist = train_one(chosen, SEED, Xc_fit, Xcat_fit, y_fit,
                              Xc_nest, Xcat_nest, y_nest, verbose=True,
                              logger=lg_final, tag="final")
    n_epochs = best["epoch"]      # 早停只用来定"训几轮"
    print(f"    最优 epoch {n_epochs}，嵌套验证 AUC {best['auc']:.6f}")

    # 全量重训时，特征变换也重新在全部 105,000 条上 fit（此时不再需要保护验证集）
    pipe = FeaturePipe().fit(build_frames(df_tr)[0])
    Xc_all, Xcat_all = make_arrays(df_tr, pipe)
    model = fit_full(chosen, SEED, Xc_all, Xcat_all, y_tr, n_epochs,
                     logger=lg_final, tag="final_retrain")
    fit_seconds = time.time() - t_fit

    # ── isotonic 校准 ──
    # 问题：网络输出的 sigmoid 概率只是"排序对"，绝对值不一定准。
    #       平均 PD 6.71% vs 实际 6.68% 看起来没问题，但那是"整体均值对"，
    #       分层看可能有系统性偏差（比如高风险段高估、低风险段低估）。
    # 做法：在嵌套验证集上拟合一个单调不减的阶梯函数，把 raw 概率映射成校准后 PD。
    #       IsotonicRegression 用 PAVA 算法求"最小二乘意义下的单调拟合"。
    # 为什么必须在验证集上拟合：测试集的标签一旦参与，PD 就带上了测试集信息。
    # out_of_bounds="clip"：测试集出现超出训练范围的概率时，夹到边界，不报错。
    Xc_nest2, Xcat_nest2 = make_arrays(df_tr.iloc[idx_nest], pipe)
    p_nest = predict(model, Xc_nest2, Xcat_nest2)
    calib = IsotonicRegression(out_of_bounds="clip").fit(p_nest, y_nest)
    print(f"    isotonic：Brier {brier_score_loss(y_nest, p_nest):.6f} → "
          f"{brier_score_loss(y_nest, calib.predict(p_nest)):.6f}")

    # ── ⑤ 内部测试集：只评这一次 ──
    print("\n[4] 内部测试集一次性评估（45,000 条）")
    Xc_va, Xcat_va = make_arrays(df_va, pipe)
    p_dl = calib.predict(predict(model, Xc_va, Xcat_va))    # 校准后的 PD
    p_tr = calib.predict(predict(model, Xc_all, Xcat_all))  # 训练集 PD，用于算 PSI

    metrics = {
        "valid_auc": auc(y_va, p_dl),
        "valid_ks": ks_stat(y_va, p_dl),
        "valid_gini": 2 * auc(y_va, p_dl) - 1,              # Gini = 2·AUC − 1
        "valid_brier": float(brier_score_loss(y_va, p_dl)), # 概率的均方误差
        "valid_logloss": float(log_loss(y_va, np.clip(p_dl, 1e-9, 1 - 1e-9))),
        "mean_pd": float(p_dl.mean()),
        "actual_bad_rate": float(y_va.mean()),
        "train_auc": auc(y_tr, p_tr),
        "pd_psi": psi(p_tr, p_dl),                          # 训练 vs 测试的 PD 分布漂移
        "n_epochs": int(n_epochs),
        "n_params": n_params(model),
        "fit_seconds": round(fit_seconds, 1),
        "config": chosen["name"],
    }
    print(f"    AUC {metrics['valid_auc']:.6f}  KS {metrics['valid_ks']:.6f}  "
          f"Gini {metrics['valid_gini']:.6f}  Brier {metrics['valid_brier']:.6f}")
    print(f"    均值PD {metrics['mean_pd']:.4%} / 实际 {metrics['actual_bad_rate']:.4%}"
          f"；PSI {metrics['pd_psi']:.5f}；训练集 AUC {metrics['train_auc']:.6f}"
          f"（泛化差 {metrics['train_auc'] - metrics['valid_auc']:+.6f}）")
    print(f"    参数量 {metrics['n_params']:,}；训练总耗时 {fit_seconds:.0f}s")

    # ── 日志：把三模型对照写进同一张图 ──
    # 把 XGB/评分卡的 AUC 作为常量写进 step=0，
    # 在 TensorBoard 里就会显示成一条水平线，和网络的曲线直接对比。
    lg_final.scalar("baseline/xgb_auc", auc(y_va, p_xgb), 0)
    lg_final.scalar("baseline/scorecard_auc", auc(y_va, p_card), 0)
    lg_final.scalar("compare/dl_valid_auc", metrics["valid_auc"], 0)
    lg_final.scalar("compare/dl_valid_ks", metrics["valid_ks"], 0)
    lg_final.scalar("compare/dl_brier", metrics["valid_brier"], 0)
    lg_final.hist(p_dl, "valid/pd_histogram")
    lg_final.hist(p_xgb, "valid/xgb_pd_histogram")
    lg_final.pr(y_va, p_dl)
    hp_models = TBLogger(os.path.join(run_root, "hparams_models"))
    for name, p in [("DL", p_dl), ("XGB", p_xgb), ("SC", p_card)]:
        hp_models.hparams({"model": name},
                          {"valid_auc": auc(y_va, p),
                           "valid_ks": ks_stat(y_va, p),
                           "brier": float(brier_score_loss(y_va, p))},
                          run_name=name)
    hp_models.close()
    lg_final.close()

    # ── ⑥ 配对 bootstrap：三个模型两两比 ──
    print(f"\n[5] 三模型配对 bootstrap（{N_BOOT} 次，seed={SEED}）")
    names = ["DL", "XGB", "SC"]
    boot = paired_bootstrap(y_va, [p_dl, p_xgb, p_card])
    rows = []
    for (i, j), v in boot.items():
        sig = "显著" if (v["ci_low"] > 0 or v["ci_high"] < 0) else "不显著"
        print(f"    ΔAUC({names[i]}-{names[j]}) = {v['delta']:+.5f}  "
              f"95%CI [{v['ci_low']:+.5f}, {v['ci_high']:+.5f}]  {sig}")
        rows.append({"对比": f"{names[i]}-{names[j]}", **v})
    pd.DataFrame(rows).to_csv(os.path.join(TABLE_DIR, "table_p9_bootstrap.csv"),
                              index=False, encoding="utf-8-sig")

    # ── 固定容量：三个模型都卡同一个拒绝率 ──
    # 这一步回答的是"同一张通过率表下，谁放过的坏人更少、拒掉的好人更少"。
    # 阈值用各模型自己的分位数反推，保证三者拒绝率严格相同。
    print(f"\n[6] 固定容量：三个模型都卡 {FIXED_REJECT:.2%} 拒绝率")
    thr = {"DL": thr_at_rate(p_dl, FIXED_REJECT),
           "XGB": thr_at_rate(p_xgb, FIXED_REJECT),
           "SC": thr_at_rate(p_card, FIXED_REJECT)}
    cap = []
    for name, p in [("DL", p_dl), ("XGB", p_xgb), ("SC", p_card)]:
        rej = p >= thr[name]
        fn = int(np.sum(rej & (y_va == 0)))    # 误拒好客户
        fp = int(np.sum(~rej & (y_va == 1)))   # 漏放坏客户
        cap.append({"模型": name, "阈值": thr[name], "拒绝率": float(rej.mean()),
                    "误拒好客户": fn, "漏放坏客户": fp,
                    "捕获率": float(1 - fp / y_va.sum())})
        print(f"    {name:>3} 阈值 {thr[name]:.6f} 误拒 {fn} 漏放 {fp} "
              f"捕获率 {1 - fp / y_va.sum():.4%}")
    pd.DataFrame(cap).to_csv(os.path.join(TABLE_DIR, "table_p9_capacity.csv"),
                             index=False, encoding="utf-8-sig")

    # 同容量下的成本差，也要给区间，否则"差 7 元/千人"可能只是噪声
    for c in (10, 20):
        cb = cost_bootstrap(y_va, p_dl, p_xgb, thr["DL"], thr["XGB"], c)
        print(f"    c={c} 同容量 Δ成本(DL-XGB) = {cb['delta']:+.1f}/千人 "
              f"95%CI [{cb['ci_low']:+.1f}, {cb['ci_high']:+.1f}]")

    # ── 部署口径成本：阈值在训练集上按 c 选，再原样用到测试集 ──
    # 这是"上线时真正会做的事"：用训练集（含标签）定阈值，冻结后上线。
    print("\n[7] 成本口径：阈值按 c 在训练集上选，应用到内部测试集")
    p_xgb_tr = xgb_obj["calibrator"].predict(
        xgb_obj["model"].predict_proba(df_tr[feats])[:, 1])
    cost_rows = []
    for c in COST_GRID:
        line = {"c": c}
        for name, p_trm, p_vam in [("DL", p_tr, p_dl), ("XGB", p_xgb_tr, p_xgb)]:
            t = best_thr_by_cost(y_tr, p_trm, c)       # 只用训练集标签
            line[f"{name}_阈值"] = t
            line[f"{name}_成本"] = cost_at(y_va, p_vam, t, c)   # 只在测试集上评
        cost_rows.append(line)
        print(f"    c={c:>3}  DL {line['DL_成本']:>7.1f}  XGB {line['XGB_成本']:>7.1f}"
              f"  Δ(DL-XGB) {line['DL_成本'] - line['XGB_成本']:>+7.1f}")
    pd.DataFrame(cost_rows).to_csv(os.path.join(TABLE_DIR, "table_p9_cost.csv"),
                                   index=False, encoding="utf-8-sig")

    # ── 缺失鲁棒性：模拟"申请人集体隐藏收入" ──
    # 做法：从测试集里随机挑 20% 原本有收入的人，把收入置为缺失，重新预测。
    # 为什么这是本模块最有信息量的一条：
    #   网络必须插补（中位数），缺失方向一变，插出来的值就是错的；
    #   树模型把缺失当独立取值，比例变化只改变样本分配。
    #   所以这不是"网络更脆"，而是两种缺失处理机制的结构性差别。
    print("\n[8] 缺失鲁棒性：模拟集体隐藏收入（内部测试集缺失率 +20pp）")
    rng = np.random.default_rng(SEED)
    hide = rng.choice(df_va.index[df_va["MonthlyIncome"].notna()].values,
                      size=int(0.20 * len(df_va)), replace=False)
    df_hide = df_va.copy()
    df_hide.loc[hide, "MonthlyIncome"] = np.nan
    Xc_h, Xcat_h = make_arrays(df_hide, pipe)
    p_dl_h = calib.predict(predict(model, Xc_h, Xcat_h))
    p_xgb_h = xgb_obj["calibrator"].predict(
        xgb_obj["model"].predict_proba(df_hide[feats])[:, 1])
    rob = []
    for name, a0, a1 in [("DL", auc(y_va, p_dl), auc(y_va, p_dl_h)),
                         ("XGB", auc(y_va, p_xgb), auc(y_va, p_xgb_h))]:
        rob.append({"模型": name, "原AUC": a0, "缺失+20pp": a1, "AUC降幅": a0 - a1})
        print(f"    {name:>3} {a0:.6f} → {a1:.6f}   降 {a0 - a1:+.6f}")
    print(f"    DL 多降 {rob[0]['AUC降幅'] - rob[1]['AUC降幅']:+.6f}"
          f"（{rob[0]['AUC降幅'] / max(rob[1]['AUC降幅'], 1e-9):.2f} 倍）")
    pd.DataFrame(rob).to_csv(os.path.join(TABLE_DIR, "table_p9_missing_robustness.csv"),
                             index=False, encoding="utf-8-sig")

    # ── 种子稳定性：结果不是某个种子的运气 ──
    stab = []
    if len(seeds) > 1:
        print(f"\n[9] 种子稳定性（{len(seeds)} 个种子，早停阶段）")
        for s in seeds:
            _, b, _ = train_one(chosen, s, Xc_fit, Xcat_fit, y_fit,
                                Xc_nest, Xcat_nest, y_nest)
            stab.append({"seed": s, "嵌套AUC": b["auc"], "最优epoch": b["epoch"]})
            print(f"    seed {s}: {b['auc']:.6f} @ {b['epoch']} ep")
        st = pd.DataFrame(stab)
        print(f"    均值 {st['嵌套AUC'].mean():.6f}  标准差 {st['嵌套AUC'].std(ddof=1):.6f}")
        st.to_csv(os.path.join(TABLE_DIR, "table_p9_seed_stability.csv"),
                  index=False, encoding="utf-8-sig")

    # ── 落盘：所有结论写成一份 json，供文档与复算引用 ──
    out = {
        "meta": {"note": "参考实现；口径与第三、四部分一致", "features": feats,
                 "train_rows": int(len(df_tr)), "valid_rows": int(len(df_va)),
                 "config": chosen["name"], "configs_evaluated": len(CONFIGS) if not skip_sweep else 1,
                 "nested_ratio": NESTED_RATIO, "seed": SEED, "seeds": list(seeds),
                 "imbalance": "不重采样、不设 pos_weight",
                 "calibration": "isotonic，拟合于嵌套验证集",
                 "tensorboard": os.path.relpath(run_root, BASE_DIR)},
        "metrics": metrics, "sweep": sweep,
        "bootstrap": rows, "capacity": cap, "cost": cost_rows,
        "missing_robustness": rob, "seed_stability": stab,
        "history_nested_auc": hist,
    }
    with open(os.path.join(DATA_DIR, "dl_objects.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)

    print(f"\n完成：{(time.time() - t0) / 60:.1f} 分钟 -> {SCRIPT_OUT}")
    tb_exe = os.path.join(os.path.dirname(sys.executable), "tensorboard.exe")
    print("TensorBoard（另开一个终端窗口运行，保持不关）：")
    print(f'  "{tb_exe}" --logdir "{run_root}"')
    print("  浏览器打开 http://127.0.0.1:6006 ，Ctrl+C 停止服务")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sweep", action="store_true")
    ap.add_argument("--seeds", default="42")
    args = ap.parse_args()
    main(args.skip_sweep, tuple(int(s) for s in args.seeds.split(",") if s.strip()))


# ══════════════════════════════════════════════════════════════════════════════
# 附｜练手清单：改一个数，看一个结论
# ══════════════════════════════════════════════════════════════════════════════
#
# 读代码只是"看懂"，改代码才是"学会"。下面 7 个实验都只改一处，1~15 分钟能跑完，
# 每一个都能直接对应上面某一站的结论。建议按顺序做，做完你对这份数据的直觉就建立了。
#
# ① 表示有多重要（对应站 3）
#    把 CONFIGS 里的 emb 从 6 改成 1，重新跑 --skip-sweep。
#    预期：AUC 掉到 0.84x。说明"每个计数取值一个独立向量"不是装饰，是信息容量。
#
# ② 缺失指示位有多重要（对应站 3、站 8 的缺失鲁棒性）
#    注释掉 build_frames 里 miss 的两行，让 xc 只剩 4 列。
#    预期：AUC 略降，但"缺失 +20pp 后的降幅"会明显变大。
#    这条能让你亲手复现"树的缺失处理 > 网络的插补"这个机制。
#
# ③ 过拟合长什么样（对应站 4、站 5）
#    把 dropout 改成 0、weight_decay 改成 0，重跑。
#    预期：训练集 AUC 明显上升、验证集在 8~10 轮后开始掉，
#    你会看到"loss 还在降、AUC 已经见顶"——这就是早停存在的理由。
#
# ④ batch 大小的影响（对应站 5）
#    把 BATCH 从 2048 改成 256，重跑 --skip-sweep。
#    预期：每 epoch 从 44 步变 349 步，前几轮学得更快，但总耗时明显上升。
#    同时注意：OneCycle 的 total_steps 是 MAX_EPOCHS*n_steps，改 batch 会自动跟着变。
#
# ⑤ 早停的耐心值（对应站 6）
#    把 PATIENCE 从 8 改成 2，重跑 --skip-sweep。
#    预期：在验证 AUC 的噪声里提前停下，最终测试 AUC 变差 0.001~0.003。
#    这条是"为什么 patience 不能太小"的实证。
#
# ⑥ 校准到底改了什么（对应站 8）
#    在 [4] 评估前加一行：p_raw = predict(model, Xc_va, Xcat_va)，
#    然后比较 p_raw 与 p_dl 的 Brier、以及各自的风险十分位实际违约率。
#    预期：AUC 完全相同（单调变换不改排序），但 Brier 和分层 PD 会变好看。
#
# ⑦ 一标准误规则是否真的在起作用（对应站 6）
#    把选择逻辑临时改成 chosen = 嵌套AUC 第一名（mlp-64-shallow 恰好也是第一名，
#    所以换成 --skip-sweep 的 mlp-256x2 对比），看两者测试 AUC 差多少。
#    预期：差距小于 MDE（0.003），说明"排名本身没有信息"，规则不是形式主义。
#
# 最后一条建议：每改一次，都问自己"这个改动影响的是**表示**、**容量**、
# **正则**，还是**优化**？四类里只有第一类是这份数据的瓶颈。
# ══════════════════════════════════════════════════════════════════════════════


