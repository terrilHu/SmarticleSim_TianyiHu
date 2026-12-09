"""
scaling_groupsize_errorbar.py
-----------------------------
Largest and mean group size vs swarm size N on one axis, with 95% CI error
bars: the scaling_groupsize_errorbar_combined_wide figure in E:/1005_scaling.
No axis labels or title; legend lower right without frame; all text Arial and
editable in SVG / PDF.

x axis modes:
    linear      0-1050, labels at 10 50 100 150 300 500 1000
    log         every N labelled
    compressed  linear up to --break (500), then drawn at --squeeze of its true
                width; a // mark on the x axis shows the break

Usage:
    python analysis/scaling_groupsize_errorbar.py <largest.csv> <mean.csv> <out stem> \
        [--xscale linear|log|compressed] [--break 500] [--squeeze 0.2]

Inputs used for the figure: E:/1005_scaling/datafile/scaling_largest_groupsize.fixedwindow.csv
and scaling_mean_groupsize.fixedwindow.csv. Writes <out stem>.png/.svg/.pdf.
"""
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, NullLocator

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 11,
    "svg.fonttype": "none",   # SVG: <text> elements, not glyph paths
    "pdf.fonttype": 42,       # PDF: embedded TrueType, text stays editable
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def break_mark(ax, x, y=0.0, base=None, color="black", half_gap_pt=3.0, size_pt=4.5,
               gap_width_pt=3.0, mew=1.0):
    """// at (x, y): a white gap between two slashes, cut into whatever line passes
    there. base: transform of (x, y); default x in data, y in axes fraction (the
    bottom spine at y = 0)."""
    from matplotlib.lines import Line2D
    from matplotlib.transforms import ScaledTranslation
    base = base or ax.get_xaxis_transform()
    off = lambda pt: base + ScaledTranslation(pt / 72, 0, ax.figure.dpi_scale_trans)
    kw = dict(clip_on=False, xdata=[x], ydata=[y])
    ax.add_line(Line2D(transform=off(0), marker="_", ms=2 * half_gap_pt, mew=gap_width_pt,
                       color="white", zorder=5, **kw))
    for sgn in (-1, 1):
        ax.add_line(Line2D(transform=off(sgn * half_gap_pt), marker=[(-0.55, -1), (0.55, 1)],
                           ms=2 * size_pt, mew=mew, color=color, zorder=6, **kw))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("largest_csv")
    ap.add_argument("mean_csv")
    ap.add_argument("out")
    ap.add_argument("--xscale", choices=("linear", "log", "compressed"), default="linear")
    ap.add_argument("--break", dest="brk", type=float, default=500)
    ap.add_argument("--squeeze", type=float, default=0.2,
                    help="compressed: width factor applied beyond --break")
    a = ap.parse_args()

    lg = pd.read_csv(a.largest_csv).sort_values("N")
    mn = pd.read_csv(a.mean_csv).sort_values("N")
    series = [  # frame, column prefix, colour, marker, legend text
        (lg, "largest", "#08306b", "o", "Maximum group size"),
        (mn, "mean_size_w", "#e6550d", "s", "Average group size"),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    if a.xscale == "compressed":
        B, K = a.brk, a.squeeze
        fwd = lambda x: np.where(x <= B, x, B + (x - B) * K)
        inv = lambda y: np.where(y <= B, y, B + (y - B) / K)
        ax.set_xscale("function", functions=(fwd, inv))

    handles = []
    for d, col, color, marker, label in series:
        N = d["N"].to_numpy(float)
        m = d[f"{col}_mean"].to_numpy()
        ci = d[f"{col}_ci95_halfwidth"].to_numpy()
        ax.errorbar(N, m, yerr=ci, fmt=marker, ms=6, color=color, ecolor=color,
                    elinewidth=1.2, capsize=3, zorder=3)
        # linear / log: the sparse 500 -> 1000 stretch is dashed; compressed: the
        # break marks already say so, and the whole curve is solid
        compressed = a.xscale == "compressed"
        k = np.ones(len(N), bool) if compressed else N <= 500
        h, = ax.plot(N[k], m[k], color=color, lw=1.6, marker=marker, ms=6, zorder=2)
        if not compressed:
            ax.plot(N[-2:], m[-2:], color=color, lw=1.6, ls=(0, (4, 3)), zorder=2)
        h.set_label(label)
        handles.append(h)

    ax.legend(handles=handles, loc="lower right", frameon=False, handlelength=2.5)
    ax.set_ylim(0, 21)
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.yaxis.set_minor_locator(MultipleLocator(2.5))

    # x ticks at every sampled N, no grid; only the labels that fit are written
    Ns = sorted(set(lg["N"]) | set(mn["N"]))
    if a.xscale == "log":
        ax.set_xscale("log")
        ax.set_xlim(8, 1250)
        shown = Ns
    elif a.xscale == "compressed":
        ax.set_xlim(0, 1000 + 25 / a.squeeze)
        shown = [10, 50, 75, 100, 150, 300, 500, 1000]
    else:
        ax.set_xlim(0, 1050)
        shown = [10, 50, 100, 150, 300, 500, 1000]
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(int(n)) if n in shown else "" for n in Ns])
    ax.xaxis.set_minor_locator(NullLocator())
    fig.tight_layout()
    if a.xscale == "compressed":
        # break marks halfway between the break and the last N, in drawn space:
        # on the x axis, and in each series' dashed segment at the same x
        xb = a.brk + (Ns[-1] - a.brk) / 2
        break_mark(ax, xb)
        for d, col, color, _, _ in series:
            N, m = d["N"].to_numpy(float), d[f"{col}_mean"].to_numpy()
            yb = np.interp(xb, N[-2:], m[-2:])   # the segment is straight in data x past the break
            break_mark(ax, xb, yb, base=ax.transData, color=color, gap_width_pt=5.0, mew=1.6)
    for ext in (".png", ".svg", ".pdf"):
        fig.savefig(a.out + ext, dpi=200)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
