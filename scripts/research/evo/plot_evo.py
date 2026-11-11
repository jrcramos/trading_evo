"""
Chart of evolution runs, every generation (scripts/research/evo/evo_snapshots.m output): the best strategy's yearly return on train,
validation and test years (average per asset) next to 1x spot buy-and-hold, and below it the number of inputs the strategy uses.
One column per run. Written to scripts/research/_work/evo/<out>.png.

    python -m scripts.research.evo.plot_evo sparse_c002 sparse_c005 sparse_c010 --out sparse_runs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "scripts" / "research" / "_work" / "evo"
SERIES = {"train": "#2a78d6", "validation": "#eb6834", "test": "#1baf7a"}     # reference categorical slots 1-3 (validated)
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb"
TITLES = {"all_l0": "all 265 inputs", "noknn_l0": "without the KNN readings", "all_l02": "all inputs, weight penalty",
          "sparse_c002": "cost 0.2% a year per input", "sparse_c005": "cost 0.5% a year per input",
          "sparse_c010": "cost 1% a year per input",
          "long_c002": "500k evals, cost 0.2% per input", "long_c005": "500k evals, cost 0.5% per input",
          "long_c010": "500k evals, cost 1% per input",
          "contrib_all": "all 265 inputs contribute", "contrib_sig": "the 214 signals only (no KNN, no Fib)",
          "contrib_prior": "all 265, kept near measured contributions"}


def yearly(x):
    return 100 * (np.exp(np.asarray(x, float)) - 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--out", default="evo_runs")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--x", choices=("generation", "evals"), default="generation",
                    help="x axis: generation, or evaluations in thousands (runs whose generations differ in size)")
    a = ap.parse_args()
    n = len(a.tags)
    fig, axes = plt.subplots(2, n, figsize=(5.2 * n, 6.4), sharex="col", gridspec_kw={"height_ratios": [3, 1.2]},
                             squeeze=False, facecolor=SURFACE)
    for c, tag in enumerate(a.tags):
        d = pd.read_csv(WORK / "runs" / f"{tag}_snapshots_every{a.every}.csv")
        ax, ax2 = axes[0, c], axes[1, c]
        xs = d.generation if a.x == "generation" else d.evals / 1000
        hold = {}
        for role in ("train", "validation", "test"):
            col = SERIES[role]
            y = yearly(d[role])
            ax.plot(xs, y, color=col, lw=2)
            ax.annotate(f"{role} {y[-1]:+.0f}%", (xs.iloc[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK)
            hold[role] = yearly(d[f"hold_{role}"].iloc[0])
            ax.axhline(hold[role], color=col, lw=1, ls=(0, (4, 3)), alpha=0.8)
        x0 = xs.iloc[0]
        ax.annotate(f"hold, validation {hold['validation']:+.0f}%", (x0, hold["validation"]), xytext=(2, 3),
                    textcoords="offset points", fontsize=7.5, color=MUTED)
        ax.annotate(f"hold, train {hold['train']:+.0f}% / test {hold['test']:+.0f}%", (x0, max(hold["train"], hold["test"])),
                    xytext=(2, 3), textcoords="offset points", fontsize=7.5, color=MUTED)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(TITLES.get(tag, tag), fontsize=11, color=INK, loc="left")
        ax.set_ylabel("yearly return, avg per asset (%)" if c == 0 else "", color=MUTED, fontsize=9)
        if "moved" in d:          # every input contributes; how far the contributions moved from their measured start
            ax2.plot(xs, d["moved"], color="#7a7974", lw=2)
            ax2.set_ylim(bottom=0)
            ax2.set_ylabel("avg change of a\ncontribution vs start" if c == 0 else "", color=MUTED, fontsize=9)
        elif "inputs" in d:
            ax2.plot(xs, d["inputs"], color="#7a7974", lw=2)
            ax2.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=4))
            ax2.set_ylim(bottom=0)
            ax2.set_ylabel("inputs in use" if c == 0 else "", color=MUTED, fontsize=9)
        else:
            ax2.text(0.5, 0.5, "all inputs (no selection)", transform=ax2.transAxes, ha="center", va="center", color=MUTED, fontsize=9)
        ax2.set_xlabel("generation" if a.x == "generation" else "evaluations (thousands)", color=MUTED, fontsize=9)
        for x in (ax, ax2):
            x.set_facecolor(SURFACE)
            x.grid(True, color=GRID, lw=0.8)
            x.tick_params(colors=MUTED, labelsize=8)
            for s in ("top", "right"):
                x.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                x.spines[s].set_color(GRID)
        ax.margins(x=0.18)
    handles = [plt.Line2D([], [], color=SERIES[r], lw=2, label=r) for r in SERIES] + \
              [plt.Line2D([], [], color=MUTED, lw=1, ls=(0, (4, 3)), label="1x spot buy-and-hold (same colour per period)")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = WORK / f"{a.out}.png"
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
