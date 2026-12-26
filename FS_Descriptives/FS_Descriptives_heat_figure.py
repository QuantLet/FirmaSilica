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
    fig.savefig(HERE / "fig10_heat.pdf", transparent=True, dpi=300); fig.savefig(HERE / "fig10_heat.png", transparent=True, dpi=200); plt.close(fig)


if __name__ == "__main__":
    heat()
