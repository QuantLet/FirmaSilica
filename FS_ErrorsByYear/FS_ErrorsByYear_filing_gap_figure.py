"""Figure of the paper drawn from the aggregate file in this folder, as pdf and as png. Computer Modern as in the text,
black axes, transparent background, legend below the plot where a legend is needed."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AGG = HERE
BLACK, BLUE, ORANGE, RED, MAGENTA = "#000000", "#1545eb", "#ff6815", "#f12d51", "#ad1496"
W = 6.3
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 10, "legend.fontsize": 9.5,
    "axes.titlesize": 10, "text.color": BLACK, "axes.labelcolor": BLACK, "axes.edgecolor": BLACK,
    "xtick.color": BLACK, "ytick.color": BLACK, "axes.linewidth": 0.7, "xtick.major.width": 0.7,
    "ytick.major.width": 0.7, "xtick.major.size": 3, "ytick.major.size": 3, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42, "axes.axisbelow": True,
    "grid.color": BLACK, "grid.alpha": 0.14, "grid.linewidth": 0.5})


def save(fig, name):
    fig.savefig(HERE / name, transparent=True)
    fig.savefig(HERE / name.replace(".pdf", ".png"), transparent=True, dpi=200)
    plt.close(fig)


def legend_below(fig, handles, y=0.0):
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), handletextpad=0.5, columnspacing=2.0)


def filing_gap():
    """Mean annual errors and the years in which Claude Haiku 5.5 gains. Values in filing_gap.csv, million lei, as in the
    summary table. Panel A: mean annual error, one row per forecast. Panel B: annual error of the matched historical
    forecast less that of Claude Haiku 5.5. To change a figure or a label, edit the csv and draw the figure again."""
    d = pd.read_csv(HERE / "filing_gap.csv", dtype={"label": str})
    A, B = d[d.panel == "A"], d[d.panel == "B"]
    ink = {BLUE: "#163ca7", RED: "#c41540"}
    heading = {"t-2": "Accounts for $t-2$"}
    num = lambda v, plus=False: ("$-$" if v < 0 else "+" if plus else "") + f"{abs(v):,.1f}"
    left, right = -71, 190                                   # panel A in million lei; the labels sit left of zero
    # vertical positions of panel A, top to bottom, in centimetres
    rows, marks, y = [], [], 0.0
    for k, (accounts, g) in enumerate(A.groupby("accounts", sort=False)):
        if k: y -= 0.52; marks.append(("rule", y)); y -= 0.30
        marks.append(("head", y, heading[accounts])); first = y - 0.62
        for j, r in enumerate(g.itertuples()): rows.append((first - 0.86 * j, r))
        y = first - 0.86 * (len(g) - 1); marks.append(("grid", y - 0.42, first + 0.42))
    bottom_a = y - 0.42; top_a, low_a = 0.77, bottom_a - 0.50
    top_b, low_b = 0.64, -0.15 - 0.49 * len(B) - 0.30
    ea, eb, gap = top_a - low_a, top_b - low_b, 0.15
    fig = plt.figure(figsize=(W, (ea + eb + gap) / 2.54))
    a = fig.add_axes([.004, (eb + gap) / (ea + eb + gap), .992, ea / (ea + eb + gap)]); b = fig.add_axes([.004, 0, .992, eb / (ea + eb + gap)])
    for ax in (a, b): ax.axis("off")
    a.set(xlim=(left, right), ylim=(low_a, top_a))
    a.text(left, 0.57, "A   Forecast", va="center"); a.text(0, 0.57, "Mean annual error, 2018 to 2026 (million lei)", va="center")
    a.plot([left, right], [0.30, 0.30], color=BLACK, alpha=.3, lw=.6)
    for m in marks:
        if m[0] == "rule": a.plot([left, right], [m[1], m[1]], color=BLACK, alpha=.18, lw=.6)
        elif m[0] == "head": a.text(left, m[1], m[2], va="center", fontsize=8.5)
        else:
            for x in (50, 100, 150): a.plot([x, x], m[1:], color=BLACK, alpha=.14, lw=.5, zorder=0)
            a.plot([0, 0], m[1:], color=BLACK, alpha=.55, lw=.7, zorder=3)
    for x in (0, 50, 100, 150): a.text(x, bottom_a - 0.27, f"{x:,}", ha="center", va="center", fontsize=8.5)
    for y, r in rows:
        col = RED if r.label in ("Claude Haiku 5.5", "GPT-6 Sol") else BLUE
        if pd.isna(r.detail): a.text(left, y, r.label, va="center")
        else: a.text(left, y + 0.15, r.label, va="center"); a.text(left, y - 0.18, r.detail, va="center", fontsize=8.5)
        a.barh(y, r.value, height=0.51, color=col, zorder=2)
        a.text(r.value + 1.6, y, num(r.value), va="center", color=ink[col], zorder=4)
    lb, rb = -312, 490                                          # panel B
    b.set(xlim=(lb, rb), ylim=(low_b, top_b))
    b.text(lb, 0.44, "B   Annual difference in absolute error, both forecasts using $t-2$ accounts (million lei)", va="center")
    b.plot([lb, rb], [0.16, 0.16], color=BLACK, alpha=.3, lw=.6)
    b.text(-4, -0.14, "Historical rates closer", ha="right", va="center", fontsize=8.5, color=ink[BLUE])
    b.text(4, -0.14, "Claude Haiku 5.5 closer", ha="left", va="center", fontsize=8.5, color=ink[RED])
    foot = -0.15 - 0.49 * len(B) - 0.19
    for x in (-200, -100, 100, 200, 300, 400): b.plot([x, x], [foot, -0.40], color=BLACK, alpha=.10, lw=.5, zorder=0)
    for n, r in enumerate(B.itertuples(), 1):
        y, v = -0.15 - 0.49 * n, r.value
        b.text(lb, y, r.label, va="center")
        b.barh(y, v, height=0.29, color=RED if v > 0 else BLUE, zorder=2)
        b.text(v + (3 if v > 0 else -3), y, num(v, plus=True), va="center", ha="left" if v > 0 else "right", fontsize=8.5,
               color=ink[RED if v > 0 else BLUE])
        if r.label == "2022": b.plot([lb, rb], [y - 0.245, y - 0.245], color=BLACK, alpha=.34, lw=.6, ls=(0, (4, 3)))
    b.plot([0, 0], [foot, -0.40], color=BLACK, alpha=.65, lw=.7, zorder=3)
    save(fig, "filing_gap.pdf")


if __name__ == "__main__":
    filing_gap()
