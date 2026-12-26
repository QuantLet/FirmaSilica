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


def models_gain():
    """Gain of each language model over the matched historical forecast, with paired 95% intervals. Values in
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


if __name__ == "__main__":
    models_gain()
