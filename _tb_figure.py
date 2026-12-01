# -*- coding: utf-8 -*-
"""
把 TensorBoard 事件文件渲染成一张可直接放进方案的图。

只读 runs/ 下的事件文件，不训练、不改结果。
    python _tb_figure.py            # 取最新一次 run
    python _tb_figure.py <run目录>   # 指定某次 run
"""

import glob
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(BASE_DIR, "output", "deep learning", "runs")
FIG_DIR = os.path.join(BASE_DIR, "output", "deep learning", "figs")

NAVY = "#1F3864"
BLUE = "#2E5284"
GRAY = "#8C8C8C"
ACCENT = "#C0504D"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.edgecolor"] = "#BFBFBF"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["grid.color"] = "#E8E8E8"
plt.rcParams["grid.linewidth"] = 0.7
plt.rcParams["font.size"] = 8


def load_scalars(path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(path, size_guidance={"scalars": 0, "histograms": 0})
    ea.Reload()
    out = {}
    for tag in ea.Tags().get("scalars", []):
        ev = ea.Scalars(tag)
        out[tag] = (np.array([e.step for e in ev]), np.array([e.value for e in ev]))
    return out


def latest_run():
    """取最新的完整实验目录。

    新布局固定为 runs/latest（一次实验 = 一个 run），旧的实验被移到 runs_archive/，
    所以这里优先用它；兼容旧布局时再回退到扫描时间戳目录。
    """
    fixed = os.path.join(RUNS_DIR, "latest")
    if os.path.isdir(fixed):
        for cand in (fixed, os.path.join(fixed, "final")):
            if os.path.isdir(cand):
                try:
                    if "baseline/xgb_auc" in load_scalars(cand):
                        return fixed
                except Exception:
                    pass
    runs = sorted((d for d in glob.glob(os.path.join(RUNS_DIR, "*")) if os.path.isdir(d)),
                  reverse=True)
    if not runs:
        raise SystemExit("runs/ 下没有事件目录，先跑 deep learning experiment.py")
    for d in runs:
        for cand in (os.path.join(d, "final"), d):
            if os.path.isdir(cand):
                try:
                    if "baseline/xgb_auc" in load_scalars(cand):
                        return d
                except Exception:
                    pass
    raise SystemExit("没有找到完整 run（需要 final/baseline）；可在命令行手动指定目录")


def main(run_dir):
    """兼容两种布局：新布局（一次实验一个 run，所有 tag 在同一目录）与旧布局（sweep/<配置> 子目录）。"""
    final_dir = os.path.join(run_dir, "final")
    if os.path.isdir(final_dir):
        final = load_scalars(final_dir)
        sweep = {os.path.basename(d): load_scalars(d)
                 for d in glob.glob(os.path.join(run_dir, "sweep", "*"))}
    else:
        final = load_scalars(run_dir)
        sweep = {}
        for tag, (ep, v) in final.items():
            m = re.match(r"sweep/(.+)/val_auc$", tag)
            if m:
                sweep[m.group(1)] = {tag: (ep, v)}

    base = final.get("baseline/xgb_auc")
    xgb = float(base[1][0]) if base else float("nan")
    sc = float(final["baseline/scorecard_auc"][1][0]) if "baseline/scorecard_auc" in final else float("nan")

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.25), dpi=200)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.83, bottom=0.235, wspace=0.24)

    # ---- 左：7 个候选的选型曲线 ----
    ax = axes[0]
    cmap = plt.get_cmap("Blues")
    names = sorted(sweep, key=lambda n: -float(sweep[n][f"sweep/{n}/val_auc"][1].max()))
    for i, name in enumerate(names):
        tag = f"sweep/{name}/val_auc"
        if tag not in sweep[name]:
            continue
        ep, v = sweep[name][tag]
        color = cmap(0.28 + 0.58 * i / max(len(names) - 1, 1))
        lw = 1.8 if i == 0 else 1.0
        ax.plot(ep, v, color=color, lw=lw, label=name, zorder=3 if i == 0 else 2)
    ax.axhline(xgb, color=ACCENT, ls="--", lw=1.0, zorder=1)
    ax.axhline(sc, color=GRAY, ls=":", lw=1.0, zorder=1)
    ax.text(0.6, xgb + 0.0016, f"XGBoost {xgb:.4f}", color=ACCENT, fontsize=6.8,
            bbox=dict(fc="white", ec="none", pad=0.6))
    ax.text(21.5, sc - 0.0026, f"评分卡 {sc:.4f}", color="#666666", fontsize=6.8,
            bbox=dict(fc="white", ec="none", pad=0.6))
    ax.set_xlabel("epoch")
    ax.set_ylabel("嵌套验证集 AUC")
    ax.set_title("7 个候选的收敛曲线：最好的一条仍低于 XGBoost", fontsize=8, color=NAVY, pad=4)
    ax.grid(True, axis="y")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=5.6,
               frameon=False, bbox_to_anchor=(0.5, 0.005),
               handlelength=1.6, columnspacing=1.2, labelspacing=0.3)
    ax.set_ylim(0.795, max(xgb + 0.0045, 0.872))

    # ---- 右：最终模型的早停位置 ----
    ax = axes[1]
    ep, v = final["final/val_auc"]
    best_ep = int(ep[int(np.argmax(v))])
    best_v = float(np.max(v))
    stop_ep = int(ep.max())
    ax.plot(ep, v, color=NAVY, lw=1.7, label="验证 AUC")
    ax.scatter([best_ep], [best_v], color=ACCENT, s=26, zorder=4)
    ax.annotate(f"ep {best_ep}", xy=(best_ep, best_v), xytext=(best_ep + 0.6, best_v + 0.0022),
                fontsize=6.4, color=ACCENT,
                arrowprops=dict(arrowstyle="-", color=ACCENT, lw=0.5))
    ax.axvline(stop_ep, color=GRAY, ls="--", lw=0.8)
    ax.text(stop_ep - 0.8, 0.8285, f"早停 @ ep {stop_ep}", fontsize=6.4,
            color="#666666", ha="right", rotation=90, va="bottom")
    ax.axhline(xgb, color=ACCENT, ls="--", lw=1.0)
    ax.text(0.6, xgb + 0.0016, f"XGBoost {xgb:.4f}", color=ACCENT, fontsize=6.8,
            bbox=dict(fc="white", ec="none", pad=0.6))
    ax.set_xlabel("epoch")
    ax.set_ylabel("验证 AUC")
    ax.grid(True, axis="y")
    ax.set_ylim(0.826, max(xgb + 0.0045, best_v + 0.003))
    ax.set_title(f"最终模型：验证 AUC 在 ep {best_ep} 见顶后走平", fontsize=8, color=NAVY, pad=4)

    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "p9_fig01_training.png")
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print(f"saved {out}")
    print(f"run: {run_dir}")
    print(f"xgb {xgb:.6f}  scorecard {sc:.6f}  best {best_v:.6f} @ {best_ep}")
    print("sweep 最高: " + ", ".join(
        f"{n}={float(sweep[n][f'sweep/{n}/val_auc'][1].max()):.6f}" for n in names))


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else latest_run()
    main(os.path.abspath(arg))

