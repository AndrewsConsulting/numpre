"""Draw the benchmark charts (SVG) from a results folder.

    python3 benchmarks/plot.py benchmarks/m4-2026-12-04

Reads results.csv and progression.csv, writes times.svg, speedups.svg and progression.svg
next to them. Needs matplotlib.
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

# Validated categorical order (blue, orange, aqua); text stays in text inks.
C = ["#257de0", "#f47230", "#00b894"]
INK, MUTED, GRID, REF = "#1f1f1f", "#5f5f5f", "#e6e6e6", "#8a8a8a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
                     "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK})


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def log_axis(ax, lo, hi, ticks=(0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20)):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [t for t in ticks if lo <= t <= hi]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.xaxis.tick_top()
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.axvline(1, color=REF, linewidth=1.5, zorder=1)
    for s in ("left", "right", "bottom", "top"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="both", length=0)


def speedups(folder):
    rows = sorted(read(os.path.join(folder, "results.csv")), key=lambda r: float(r["speedup_all"]))
    a = [float(r["speedup_all"]) for r in rows]
    o = [float(r["speedup_1core"]) for r in rows]
    n = len(rows)
    fig, ax = plt.subplots(figsize=(9, 0.32 * n + 1.4))
    lo, hi = min(a + o) * 0.75, max(a + o) * 1.6
    log_axis(ax, lo, hi)
    for i in range(n):
        ax.plot([min(a[i], o[i]), max(a[i], o[i])], [i, i], color=GRID, linewidth=2, zorder=2)
    ax.scatter(o, range(n), s=46, color=C[1], edgecolor="white", linewidth=1.5, zorder=3, label="numpre, 1 core")
    ax.scatter(a, range(n), s=46, color=C[0], edgecolor="white", linewidth=1.5, zorder=4, label="numpre, all 10 cores")
    for i in range(n):
        ax.text(max(a[i], o[i]) * 1.08, i, f"{a[i]:.2f}×", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r["workload"] for r in rows], fontsize=8.5)
    ax.set_ylim(-1.3, n - 0.3)
    ax.set_title("numpre speed-up over NumPy on Apple M4\nNumPy time ÷ numpre time, log scale. Right of the\nNumPy line = numpre faster. Labels: all cores.",
                 loc="left", fontsize=11, color=INK, pad=28)
    ax.text(1, -0.75, " ← NumPy (1×)", color=MUTED, fontsize=9, va="top", ha="left")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    out = os.path.join(folder, "speedups.svg")
    fig.savefig(out, format="svg", metadata={"Date": None})
    plt.close(fig)
    return out


def progression(folder):
    rows = read(os.path.join(folder, "progression.csv"))
    runs = list(dict.fromkeys(r["run"] for r in rows))
    works = list(dict.fromkeys(r["workload"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.95 * len(works) + 1.6), sharey=True)
    vals = [float(r[k]) for r in rows for k in ("speedup_all", "speedup_1core")]
    lo, hi = min(vals) * 0.7, max(vals) * 2.2
    h = 0.8 / len(runs)
    for ax, field, title in ((axes[0], "speedup_all", "numpre on all 10 cores"), (axes[1], "speedup_1core", "numpre on 1 core")):
        log_axis(ax, lo, hi, ticks=(0.02, 0.1, 1, 10))
        for wi, w in enumerate(works):
            for ri, run in enumerate(runs):
                r = next(x for x in rows if x["workload"] == w and x["run"] == run)
                v = float(r[field])
                y = wi + (ri - (len(runs) - 1) / 2) * h
                ax.barh(y, v - lo, left=lo, height=h * 0.86, color=C[ri], label=run if wi == 0 else None, zorder=2)
                ax.text(v * 1.06, y, f"{v:.2f}×", va="center", fontsize=7.5, color=INK)
        ax.set_title(title, loc="left", fontsize=10, color=INK, pad=24)
    axes[0].set_yticks(range(len(works)))
    axes[0].set_yticklabels(works, fontsize=8.5)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(runs), frameon=False, fontsize=9)
    fig.suptitle("How each Mac change moved numpre's speed-up over NumPy (Apple M4, three runs)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    out = os.path.join(folder, "progression.svg")
    fig.savefig(out, format="svg", metadata={"Date": None})
    plt.close(fig)
    return out


def times(folder):
    """NumPy and numpre side by side: time per workload (lower is better)."""
    rows = read(os.path.join(folder, "results.csv"))
    series = [("numpy_ms", "NumPy", C[2]), ("numpre_all_ms", "numpre, all 10 cores", C[0]), ("numpre_1core_ms", "numpre, 1 core", C[1])]
    n = len(rows)
    fig, ax = plt.subplots(figsize=(9, 0.62 * n + 1.6))
    allv = [float(r[k]) for r in rows for k, _, _ in series]
    lo, hi = min(allv) * 0.5, max(allv) * 6
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [t for t in (0.001, 0.01, 0.1, 1, 10, 100) if lo <= t <= hi]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} ms"))
    ax.xaxis.tick_top()
    ax.grid(axis="x", color=GRID, linewidth=1)
    for sp in ("left", "right", "bottom", "top"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="both", length=0)
    h = 0.27
    for i, r in enumerate(rows):
        for j, (k, label, col) in enumerate(series):
            v = float(r[k])
            y = i + (j - 1) * h
            ax.barh(y, v - lo, left=lo, height=h * 0.86, color=col, label=label if i == 0 else None, zorder=2)
            ax.text(v * 1.08, y, f"{v:g}", va="center", fontsize=7, color=INK)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r["workload"] for r in rows], fontsize=8.5)
    ax.set_ylim(n - 0.5, -0.6)
    ax.set_title("Time per workload on Apple M4: NumPy vs numpre\n(milliseconds, log scale; shorter bar = faster)",
                 loc="left", fontsize=11, color=INK, pad=62)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.008), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout()
    out = os.path.join(folder, "times.svg")
    fig.savefig(out, format="svg", metadata={"Date": None})
    plt.close(fig)
    return out


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "m4-2026-12-04")
    print(times(folder))
    print(speedups(folder))
    print(progression(folder))
