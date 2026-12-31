"""Figures 2, F.1 and J.1, from aggregates only."""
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
    plt.close(fig)


def legend_below(fig, handles, y=0.0):
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), handletextpad=0.5, columnspacing=2.0)


def heat():
    ceilings = (65_000, 65_000, 100_000, 500_000, 1_000_000, 1_000_000, 1_000_000, 1_000_000, 1_000_000, 500_000, 500_000, 250_000)
    data = pd.read_csv(HERE / "desc_heat.csv"); years = list(range(2014, 2026))
    assert sorted(data.year.unique()) == years
    cmap = LinearSegmentedColormap.from_list("density", [(0, "#10186e"), (.30, BLUE), (.5, "#ffffff"), (.70, ORANGE), (1, "#a32a00")])
    norm = LogNorm(1 / 3, 3, clip=True)
    fig = plt.figure(figsize=(W, 3.6))
    grid = fig.add_gridspec(1, 3, left=.005, right=.98, bottom=.3, top=.93, width_ratios=(1.25, 3.7, 2.5), wspace=.09)
    labels, full, zoom = [fig.add_subplot(g) for g in grid]
    labels.set_xlim(0, 1); labels.axis("off")
    for ax in (labels, full, zoom):
        ax.set_ylim(len(years) - .5, -.5); ax.set_yticks([])
    for ax, x, text in ((labels, 0, "Year"), (labels, .42, "Ceiling"), (full, 0, "Reported revenue"), (zoom, 0, "Revenue relative to the ceiling")):
        ax.text(x, 1.03, text, transform=ax.transAxes, ha="left", va="bottom")
    for ax in (full, zoom):
        for s in ("left", "top", "right"): ax.spines[s].set_visible(False)
        ax.tick_params(which="minor", bottom=False)
    for i, (year, ceiling) in enumerate(zip(years, ceilings)):
        g = data.loc[data.year == year].sort_values("lo")
        assert np.allclose(g.hi.to_numpy()[:-1], g.lo.to_numpy()[1:])
        edges = np.r_[g.lo, g.hi.iloc[-1]]; mid = np.log(np.sqrt(edges[:-1] * edges[1:])); share = g.share.to_numpy()
        fit_bins = (share > 0) & ((np.exp(mid) < .7 * ceiling) | (np.exp(mid) > 1.3 * ceiling))
        fit = np.exp(np.polyval(np.polyfit(mid[fit_bins], np.log(share[fit_bins]), 5), mid))
        ratio = np.where(share > 0, share, np.nan) / fit
        labels.text(0, i, str(year), va="center")
        labels.text(.42, i, f"EUR {ceiling // 1000}k" if ceiling < 1e6 else "EUR 1m", va="center")
        for ax, x, mark in ((full, edges, ceiling), (zoom, edges * 100 / ceiling, 100)):
            ax.pcolormesh(x, [i - .5, i + .5], ratio[None, :], cmap=cmap, norm=norm, shading="flat", edgecolors="face", linewidth=0, snap=True, rasterized=True)
            ax.plot([mark, mark], [i - .5, i + .5], color=BLACK, lw=1.4, solid_capstyle="butt", zorder=4)
        if i and ceilings[i - 1] != ceiling:
            for ax in (labels, full, zoom): ax.axhline(i - .5, color=BLACK, lw=.6, zorder=3)
    full.set_xscale("log"); full.set_xlim(edges[[0, -1]])
    full.set_xticks([2e4, 65e3, 250e3, 1e6, 2e6], ["20k", "65k", "250k", "1m", "2m"]); full.set_xlabel("Annual revenue (EUR, log scale)")
    zoom.set_xlim(75, 125); zoom.set_xticks([80, 90, 100, 110, 120]); zoom.set_xlabel("Share of the annual ceiling (%)")
    fig.text(.005, .1, "Observed over fitted density", va="center")
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes([.38, .085, .5, .03]), orientation="horizontal", ticks=[1 / 3, .5, 1, 2, 3])
    bar.set_ticklabels([r"$\leq$0.33", "0.5", "1", "2", r"$\geq$3"]); bar.minorticks_off(); bar.outline.set_linewidth(.5)
    bar.ax.tick_params(length=2.5, labelsize=9, pad=2)
    fig.savefig(HERE / "fig10_heat.pdf", transparent=True, dpi=300); plt.close(fig)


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


def models_gain():
    """Gain of each language model over the matched historical forecast, with paired 95% confidence intervals. Values in
    models_gain.csv (written by make_models_table.py), million lei, as in the table by kind of year."""
    d = pd.read_csv(HERE / "models_gain.csv")
    names = list(dict.fromkeys(d.model)); periods = list(dict.fromkeys(d.period))
    fig, axes = plt.subplots(1, len(periods), figsize=(W, 2.5), sharey=True, layout="constrained")
    for ax, p in zip(axes, periods):
        g = d[d.period == p].set_index("model").loc[names]
        y = np.arange(len(names))[::-1]
        ax.axvline(0, color=BLACK, lw=0.7, alpha=.65, zorder=1)
        ax.hlines(y, g.lo, g.hi, color=BLUE, lw=1.6, zorder=2)
        ax.plot(g.gain, y, "o", color=BLUE, ms=5.5, mec="white", mew=0.8, zorder=3)
        ax.set_yticks(y, names); ax.set_ylim(-0.6, len(names) - 0.4); ax.tick_params(axis="y", length=0)
        ax.set_title(p.replace("--", " to "), loc="left"); ax.set_xlabel("Mean annual gain (million lei)"); ax.grid(axis="x")
        ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace("-", "$-$")))
    save(fig, "models_gain.pdf")



if __name__=="__main__":
    filing_gap()
    heat()
    models_gain()
