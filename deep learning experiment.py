# -*- coding: utf-8 -*-
"""
第九部分（扩展）：PyTorch 深度学习模型 —— 第三个模型，用于"证伪"而非"堆叠"

要回答的问题
------------
在 13 个结构化特征、6.68% 正例率、4.5 万条内部测试集上，再加一个神经网络，
能不能换来**统计上可检验**的判别力提升？如果不能，这个负结果和"能"一样有用：
它把"复杂模型值不值"从选型直觉变成三个模型 + 置信区间。

纪律（与第三、四部分完全一致，任何一条被破坏数字就不可比）
----------------------------------------------------------
1. 只用 credit_train_model.csv（105,000）训练；credit_valid_model.csv（45,000）只评一次。
2. 早停、超参选择、isotonic 校准、成本阈值全部取自训练集内部 15% 嵌套验证集。
3. 不做重采样、不设 pos_weight（PD 与评分卡、XGBoost 同尺度）。
4. 所有模型差异在同一批重抽样索引下做配对 bootstrap。

运行
----
    python "deep learning experiment.py"              # 全跑（约 8-10 分钟，CPU）
    python "deep learning experiment.py" --skip-sweep # 直接用默认配置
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
SEED = 42
NESTED_RATIO = 0.15
MAX_EPOCHS = 30
PATIENCE = 8
BATCH = 2048
N_BOOT = 1000
COST_GRID = (1, 2, 3, 5, 10, 20, 40, 100)
FIXED_REJECT = 0.2805  # 与第四部分 KS 阈值的拒绝率对齐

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

N_COUNT, N_FLAG = len(COUNT_COLS), len(FLAG_COLS)

# 超参候选：刻意小（11 个），用一标准误规则选，而不是"试到赢为止"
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

DEFAULT_CFG = CONFIGS[0]


# --------------------------------------------------------------------------------------
# 指标（定义与 machine learning.py 一致，便于逐项对账）
# --------------------------------------------------------------------------------------
def auc(y, p):
    return float(roc_auc_score(y, p))


def ks_stat(y, p):
    df = pd.DataFrame({"y": y, "p": p}).sort_values("p", ascending=False)
    bad = df["y"].cumsum() / max(df["y"].sum(), 1)
    good = (1 - df["y"]).cumsum() / max((1 - df["y"]).sum(), 1)
    return float(np.max(np.abs(bad - good)))


def psi(base, cur, bins=10):
    qs = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
    b = np.clip(np.digitize(base, qs[1:-1]), 0, len(qs) - 2)
    c = np.clip(np.digitize(cur, qs[1:-1]), 0, len(qs) - 2)
    out = 0.0
    for k in range(len(qs) - 1):
        pb, pc = max(np.mean(b == k), 1e-6), max(np.mean(c == k), 1e-6)
        out += (pc - pb) * np.log(pc / pb)
    return float(out)


def cost_at(y, p, thr, c):
    """1 = 一次误拒；坏客户为正类，c = 漏放/误拒"""
    rej = p >= thr
    fn = int(np.sum(rej & (y == 0)))
    fp = int(np.sum(~rej & (y == 1)))
    return (c * fp + fn) / len(y) * 1000.0


def thr_at_rate(p, reject_rate):
    return float(np.quantile(p, 1 - reject_rate))


def best_thr_by_cost(y, p, c):
    grid = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 400)))
    costs = np.array([cost_at(y, p, t, c) for t in grid])
    return float(grid[int(np.argmin(costs))])


def paired_bootstrap(y, p_list, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    aucs = np.full((n_boot, len(p_list)), np.nan)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.min() == yb.max():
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
                "p_le_0": float(np.mean(d <= 0)),
                "n_boot": int(len(d)),
            }
    return out


def cost_bootstrap(y, p_a, p_b, thr_a, thr_b, c, n_boot=300, seed=SEED):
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


# --------------------------------------------------------------------------------------
# 特征：树模型吃原始值，网络必须先决定"数怎么变向量"
# --------------------------------------------------------------------------------------
def build_frames(df):
    cont = df[CONT_COLS].copy()
    cat = pd.DataFrame(index=df.index)
    for col in COUNT_COLS:
        v = pd.to_numeric(df[col], errors="coerce")
        # 0-20 逐值成桶，>20 并入 20，缺失单独一桶 21
        cat[col] = v.fillna(21).clip(lower=0, upper=20).round().astype(int)
    for col in FLAG_COLS:
        cat[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(0, 1).astype(int)
    miss = pd.DataFrame(index=df.index)
    miss["MonthlyIncome_missing"] = df["MonthlyIncome"].isna().astype(float)
    miss["NumberOfDependents_missing"] = df["NumberOfDependents"].isna().astype(float)
    return cont, cat, miss


class FeaturePipe:
    def __init__(self):
        self.qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                      subsample=200000, random_state=SEED)
        self.medians = None

    def fit(self, cont):
        self.medians = cont.median()
        self.qt.fit(cont.fillna(self.medians))
        return self

    def transform(self, cont):
        return self.qt.transform(cont.fillna(self.medians)).astype(np.float32)


def make_arrays(df, pipe):
    cont, cat, miss = build_frames(df)
    xc = np.hstack([pipe.transform(cont), miss.values.astype(np.float32)])
    return xc, cat.values.astype(np.int64)


VOCAB = [22] * N_COUNT + [2] * N_FLAG


# --------------------------------------------------------------------------------------
# 模型：Embedding-MLP 与 FT-Transformer（同类数据上更强的结构，用来防止"负结果只是 MLP 的锅"）
# --------------------------------------------------------------------------------------
def build_model(torch, nn, kind, cfg, n_cont):
    vocab = VOCAB
    emb = cfg["emb"]

    class TabMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.embs = nn.ModuleList([nn.Embedding(v, emb) for v in vocab])
            prev = emb * len(vocab) + n_cont
            layers = []
            for h in cfg["hidden"]:
                layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(),
                           nn.Dropout(cfg["dropout"])]
                prev = h
            layers += [nn.Linear(prev, 1)]
            self.net = nn.Sequential(*layers)

        def forward(self, xc, xcat):
            e = [emb_(xcat[:, i]) for i, emb_ in enumerate(self.embs)]
            return self.net(torch.cat(e + [xc], dim=1)).squeeze(-1)

    class FTTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.embs = nn.ModuleList([nn.Embedding(v, emb) for v in vocab])
            self.cont_proj = nn.Linear(1, emb)
            self.cls = nn.Parameter(torch.zeros(1, 1, emb))
            layer = nn.TransformerEncoderLayer(
                d_model=emb, nhead=cfg["n_heads"], dim_feedforward=emb * 4,
                dropout=cfg["dropout"], activation="gelu", batch_first=True,
                norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=cfg["n_layers"])
            self.head = nn.Sequential(nn.LayerNorm(emb), nn.Linear(emb, cfg["hidden"][0]),
                                      nn.GELU(), nn.Dropout(cfg["dropout"]),
                                      nn.Linear(cfg["hidden"][0], 1))

        def forward(self, xc, xcat):
            e = [emb_(xcat[:, i]) for i, emb_ in enumerate(self.embs)]
            tokens = torch.stack(e, dim=1)                     # B × n_cat × d
            cont_tok = self.cont_proj(xc.unsqueeze(-1))        # B × n_cont × d
            tokens = torch.cat([tokens, cont_tok], dim=1)
            cls = self.cls.expand(tokens.size(0), -1, -1)
            z = self.encoder(torch.cat([cls, tokens], dim=1))[:, 0]
            return self.head(z).squeeze(-1)

    return TabMLP() if kind == "mlp" else FTTransformer()


def _iterate(torch, model, opt, sched, loss_fn, xc, xcat, yt, epochs, steps_per_epoch,
             logger=None, tag="train", step=0, log_every=10):
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(yt))
        for s in range(steps_per_epoch):
            idx = perm[s * BATCH:(s + 1) * BATCH]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss = loss_fn(model(xc[idx], xcat[idx]), yt[idx])
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if logger is not None and step % log_every == 0:
                logger.scalar(f"{tag}/loss_step", float(loss.item()), step)
    return step


def train_one(cfg, seed, Xc_fit, Xcat_fit, y_fit, Xc_val, Xcat_val, y_val, verbose=False,
              logger=None, tag="final"):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    model = build_model(torch, nn, cfg["kind"], cfg, Xc_fit.shape[1])
    xc = torch.tensor(Xc_fit, dtype=torch.float32)
    xcat = torch.tensor(Xcat_fit, dtype=torch.long)
    yt = torch.tensor(y_fit, dtype=torch.float32)
    vxc = torch.tensor(Xc_val, dtype=torch.float32)
    vxcat = torch.tensor(Xcat_val, dtype=torch.long)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    n_steps = int(np.ceil(len(yt) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["lr"], total_steps=MAX_EPOCHS * n_steps, pct_start=0.3)
    loss_fn = nn.BCEWithLogitsLoss()

    best = {"auc": -1.0, "epoch": 0}
    hist = []
    step = 0
    for ep in range(1, MAX_EPOCHS + 1):
        step = _iterate(torch, model, opt, sched, loss_fn, xc, xcat, yt, 1, n_steps,
                        logger=logger, tag=tag, step=step)
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(vxc, vxcat)).numpy()
        a = roc_auc_score(y_val, pv)
        hist.append(float(a))
        if a > best["auc"]:
            best = {"auc": float(a), "epoch": ep}
        if logger is not None:
            logger.scalar(f"{tag}/val_auc", float(a), ep)
            logger.scalar(f"{tag}/best_val_auc", best["auc"], ep)
            logger.scalar(f"{tag}/lr", float(sched.get_last_lr()[0]), ep)
        if verbose and (ep % 5 == 0 or ep == 1):
            print(f"      ep {ep:2d} val AUC {a:.6f} best {best['auc']:.6f}@{best['epoch']}")
        if ep - best["epoch"] >= PATIENCE:
            break
    return model, best, hist


def fit_full(cfg, seed, Xc, Xcat, y, epochs, logger=None, tag="final_fit"):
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
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["lr"], total_steps=max(epochs * n_steps, 1), pct_start=0.3)
    loss_fn = nn.BCEWithLogitsLoss()
    _iterate(torch, model, opt, sched, loss_fn, xc, xcat, yt, epochs, n_steps,
             logger=logger, tag=tag)
    model.eval()
    return model


def predict(model, Xc, Xcat):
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
    return int(sum(v.numel() for v in model.state_dict().values() if v.dtype.is_floating_point))


# --------------------------------------------------------------------------------------
# TensorBoard：只写事件文件，不参与任何建模决策；未安装时自动降级
# --------------------------------------------------------------------------------------
class TBLogger:
    """None-safe 的 SummaryWriter 包装：没有 tensorboard 时所有方法静默跳过。"""

    def __init__(self, logdir):
        self.logdir = logdir
        self.w = None
        if not logdir:
            return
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
            # 不同 tensorboard/numpy 版本组合下 hparams 插件可能报错；
            # 这里降级成文本，绝不让日志问题中断训练
            print(f"    [TensorBoard] add_hparams 降级为文本（{type(exc).__name__}）")
            self.w.add_text(f"hparams/{run_name}",
                            str({**hparam_dict, **metric_dict}), 0)

    def close(self):
        if self.w:
            self.w.close()


def _cfg_hparams(cfg):
    return {
        "kind": cfg["kind"],
        "hidden": "-".join(str(h) for h in cfg["hidden"]),
        "dropout": cfg["dropout"],
        "emb": cfg["emb"],
        "lr": cfg["lr"],
        "wd": cfg["wd"],
    }



# --------------------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------------------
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

    with open(os.path.join(PART4_DATA, "xgb_objects.pkl"), "rb") as f:
        xgb_obj = pickle.load(f)
    feats = list(xgb_obj["features"])

    df_tr = pd.read_csv(os.path.join(PART2_DATA, "credit_train_model.csv"))
    df_va = pd.read_csv(os.path.join(PART2_DATA, "credit_valid_model.csv"))
    scored = pd.read_csv(os.path.join(PART4_DATA, "credit_valid_xgb_scored.csv"))
    assert (df_va["Id"].values == scored["Id"].values).all(), "行序不一致"

    y_tr = df_tr[TARGET].values.astype(int)
    y_va = df_va[TARGET].values.astype(int)
    p_xgb = scored["XGB_PD"].values
    p_card = scored["评分卡PD"].values

    print(f"数据：训练 {len(df_tr)} / 内部测试 {len(df_va)}；特征 {len(feats)} 个")
    print(f"[对账] XGBoost AUC {auc(y_va, p_xgb):.6f}（第四部分记录 0.865488）"
          f"｜评分卡 AUC {auc(y_va, p_card):.6f}（0.851670）")

    idx_fit, idx_nest = train_test_split(
        np.arange(len(df_tr)), test_size=NESTED_RATIO, stratify=y_tr, random_state=SEED)
    print(f"\n[1] 嵌套切分：拟合 {len(idx_fit)} / 早停 {len(idx_nest)}")

    pipe_nest = FeaturePipe().fit(build_frames(df_tr.iloc[idx_fit])[0])
    Xc_fit, Xcat_fit = make_arrays(df_tr.iloc[idx_fit], pipe_nest)
    Xc_nest, Xcat_nest = make_arrays(df_tr.iloc[idx_nest], pipe_nest)
    y_fit, y_nest = y_tr[idx_fit], y_tr[idx_nest]

    # ---- 超参：小候选池 + 一标准误规则（与第四部分同一套选型哲学）----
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
        top = sdf.sort_values("嵌套AUC", ascending=False)
        se = float(top["嵌套AUC"].std(ddof=1) / np.sqrt(len(top)))
        thr = float(top["嵌套AUC"].max()) - se
        within = [c for c in CONFIGS
                  if float(sdf.loc[sdf["配置"] == c["name"], "嵌套AUC"].iloc[0]) >= thr]
        # 一标准误内取参数量最小的（简单优先），不是取 CV 第一名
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

    # ---- 训练与校准 ----
    print(f"\n[3] 早停 + 全量重训（seed={SEED}）")
    lg_final = lg_main
    t_fit = time.time()
    _, best, hist = train_one(chosen, SEED, Xc_fit, Xcat_fit, y_fit,
                              Xc_nest, Xcat_nest, y_nest, verbose=True,
                              logger=lg_final, tag="final")
    n_epochs = best["epoch"]
    print(f"    最优 epoch {n_epochs}，嵌套验证 AUC {best['auc']:.6f}")

    pipe = FeaturePipe().fit(build_frames(df_tr)[0])
    Xc_all, Xcat_all = make_arrays(df_tr, pipe)
    model = fit_full(chosen, SEED, Xc_all, Xcat_all, y_tr, n_epochs,
                     logger=lg_final, tag="final_retrain")
    fit_seconds = time.time() - t_fit

    Xc_nest2, Xcat_nest2 = make_arrays(df_tr.iloc[idx_nest], pipe)
    p_nest = predict(model, Xc_nest2, Xcat_nest2)
    calib = IsotonicRegression(out_of_bounds="clip").fit(p_nest, y_nest)
    print(f"    isotonic：Brier {brier_score_loss(y_nest, p_nest):.6f} → "
          f"{brier_score_loss(y_nest, calib.predict(p_nest)):.6f}")

    # ---- 一次性评估 ----
    print("\n[4] 内部测试集一次性评估（45,000 条）")
    Xc_va, Xcat_va = make_arrays(df_va, pipe)
    p_dl = calib.predict(predict(model, Xc_va, Xcat_va))
    p_tr = calib.predict(predict(model, Xc_all, Xcat_all))
    metrics = {
        "valid_auc": auc(y_va, p_dl), "valid_ks": ks_stat(y_va, p_dl),
        "valid_gini": 2 * auc(y_va, p_dl) - 1,
        "valid_brier": float(brier_score_loss(y_va, p_dl)),
        "valid_logloss": float(log_loss(y_va, np.clip(p_dl, 1e-9, 1 - 1e-9))),
        "mean_pd": float(p_dl.mean()), "actual_bad_rate": float(y_va.mean()),
        "train_auc": auc(y_tr, p_tr), "pd_psi": psi(p_tr, p_dl),
        "n_epochs": int(n_epochs), "n_params": n_params(model),
        "fit_seconds": round(fit_seconds, 1), "config": chosen["name"],
    }
    print(f"    AUC {metrics['valid_auc']:.6f}  KS {metrics['valid_ks']:.6f}  "
          f"Gini {metrics['valid_gini']:.6f}  Brier {metrics['valid_brier']:.6f}")
    print(f"    均值PD {metrics['mean_pd']:.4%} / 实际 {metrics['actual_bad_rate']:.4%}"
          f"；PSI {metrics['pd_psi']:.5f}；训练集 AUC {metrics['train_auc']:.6f}"
          f"（泛化差 {metrics['train_auc'] - metrics['valid_auc']:+.6f}）")
    print(f"    参数量 {metrics['n_params']:,}；训练总耗时 {fit_seconds:.0f}s")

    # ---- TensorBoard：三模型对照 + 校准/排序可视化 ----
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

    # ---- 三模型 bootstrap ----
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

    # ---- 同容量对比（都在 28.05% 拒绝率上）----
    print(f"\n[6] 固定容量：三个模型都卡 {FIXED_REJECT:.2%} 拒绝率")
    thr = {"DL": thr_at_rate(p_dl, FIXED_REJECT),
           "XGB": thr_at_rate(p_xgb, FIXED_REJECT),
           "SC": thr_at_rate(p_card, FIXED_REJECT)}
    cap = []
    for name, p in [("DL", p_dl), ("XGB", p_xgb), ("SC", p_card)]:
        rej = p >= thr[name]
        fn = int(np.sum(rej & (y_va == 0)))
        fp = int(np.sum(~rej & (y_va == 1)))
        cap.append({"模型": name, "阈值": thr[name], "拒绝率": float(rej.mean()),
                    "误拒好客户": fn, "漏放坏客户": fp,
                    "捕获率": float(1 - fp / y_va.sum())})
        print(f"    {name:>3} 阈值 {thr[name]:.6f} 误拒 {fn} 漏放 {fp} "
              f"捕获率 {1 - fp / y_va.sum():.4%}")
    pd.DataFrame(cap).to_csv(os.path.join(TABLE_DIR, "table_p9_capacity.csv"),
                             index=False, encoding="utf-8-sig")

    for c in (10, 20):
        cb = cost_bootstrap(y_va, p_dl, p_xgb, thr["DL"], thr["XGB"], c)
        print(f"    c={c} 同容量 Δ成本(DL-XGB) = {cb['delta']:+.1f}/千人 "
              f"95%CI [{cb['ci_low']:+.1f}, {cb['ci_high']:+.1f}]")

    # ---- 部署口径成本（阈值在训练集上选）----
    print("\n[7] 成本口径：阈值按 c 在训练集上选，应用到内部测试集")
    p_xgb_tr = xgb_obj["calibrator"].predict(
        xgb_obj["model"].predict_proba(df_tr[feats])[:, 1])
    cost_rows = []
    for c in COST_GRID:
        line = {"c": c}
        for name, p_trm, p_vam in [("DL", p_tr, p_dl), ("XGB", p_xgb_tr, p_xgb)]:
            t = best_thr_by_cost(y_tr, p_trm, c)
            line[f"{name}_阈值"] = t
            line[f"{name}_成本"] = cost_at(y_va, p_vam, t, c)
        cost_rows.append(line)
        print(f"    c={c:>3}  DL {line['DL_成本']:>7.1f}  XGB {line['XGB_成本']:>7.1f}"
              f"  Δ(DL-XGB) {line['DL_成本'] - line['XGB_成本']:>+7.1f}")
    pd.DataFrame(cost_rows).to_csv(os.path.join(TABLE_DIR, "table_p9_cost.csv"),
                                   index=False, encoding="utf-8-sig")

    # ---- 缺失鲁棒性 ----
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

    # ---- 种子稳定性 ----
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
