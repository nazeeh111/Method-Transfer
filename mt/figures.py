"""Vector figures from analysis output. No hand-entered outcome data."""

import math
import os
from pathlib import Path

os.environ.setdefault("MPL_IGNORE_SYSTEM_FONTS", "1")
os.environ.setdefault("MPLCONFIGDIR", str(Path("work/mpl").resolve()))
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .format import BUDGETS, load
from .worlds import TEST

NAMES = {
    "transfer": "Source donor",
    "raw": "Raw history",
    "idea": "IDEA-style",
    "blind": "Blind donor",
    "meta": "Meta-TTL v1",
    "meta4": "Meta-TTL v4",
}
READERS = {"attention": "Attention", "gru": "GRU"}
BLUE = "#125D7D"
OCHRE = "#AC481B"
INK = "#1B2630"
GRAY = "#596770"
GRID = "#DDE3E5"
GREEN = "#237762"
mpl.rcParams.update(
    {
        "font.size": 8.5,
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.edgecolor": "#96A2A6",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "xtick.major.size": 2.5,
        "ytick.major.size": 0,
        "axes.linewidth": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.axisbelow": True,
        "lines.solid_capstyle": "round",
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 9.5,
    }
)


def finish(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        folder / (name + ".pdf"),
        metadata={"CreationDate": None, "ModDate": None, "Creator": "Matplotlib"},
    )
    plt.close(fig)


def curves(report, folder):
    ref = report["reference"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.70), sharey=True)
    fig.subplots_adjust(left=0.091, bottom=0.195, top=0.762, right=0.981, wspace=0.153)
    styles = [("transfer", BLUE, "o", "-"), (ref, OCHRE, "s", "--")]
    if ref != "blind":
        styles.append(("blind", GRAY, "^", ":"))
    extrema = [25.0]
    for r, (model, title) in enumerate(READERS.items()):
        ax = axes[r]
        ax.set_title(title, pad=5)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_xlabel("Practice interactions", labelpad=3)
        ax.set_xticks(BUDGETS)
        ax.set_xlim(-0.45, 16.45)
        for i, (method, col, mk, ls) in enumerate(styles):
            summary = report["methods"][method]["by_reader"][model]["checkpoints"]
            mean, low, high = [[100 * s[k] for s in summary] for k in ("mean", "low", "high")]
            extrema.extend(low + high)
            if i < 2:
                ax.fill_between(BUDGETS, low, high, color=col, alpha=0.12, lw=0)
            ax.plot(
                BUDGETS,
                mean,
                color=col,
                marker=mk,
                markersize=3.6,
                markeredgewidth=0.9,
                markerfacecolor=col if i == 0 else "white",
                linewidth=1.45 if i < 2 else 1.05,
                linestyle=ls,
                label=NAMES[method],
                zorder=7 - i,
            )
        ax.axhline(25, color=INK, linewidth=0.8, linestyle=(0, (3, 3)), label="Independent rule")
        if not r:
            ax.set_ylabel("Accuracy (%)")
    lower = 5 * math.floor((min(extrema) - 0.75) / 5)
    upper = 5 * math.ceil((max(extrema) + 0.6) / 5)
    step = 5 if upper - lower <= 30 else 10
    axes[0].set_ylim(lower, upper)
    axes[0].set_yticks(np.arange(lower, upper + 0.01, step))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(
        h,
        l,
        ncol=len(h),
        loc="upper center",
        bbox_to_anchor=(0.51, 1.01),
        columnspacing=1.25,
        handletextpad=0.48,
        borderaxespad=0.25,
        fontsize=8.15,
    )
    finish(fig, folder, "curves")


def contrasts(report, folder):
    d = report["comparisons"][report["reference"]]
    rows = [(name.title(), d["by_family"][name]["area"]) for name in TEST]
    rows.append(("Pooled", d["main"]["area"]))
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.48), gridspec_kw={"width_ratios": [1.08, 0.94]})
    fig.subplots_adjust(left=0.114, bottom=0.256, top=0.807, right=0.971, wspace=0.36)
    a, b = ax
    a.set_title("Paired differences by task", pad=9)
    b.set_title("One point per discovery", pad=9)
    a.axvline(0, color=GRAY, lw=0.8, ls="--")
    a.set_yticks(np.arange(len(rows))[::-1], [name for name, _ in rows])
    a.get_yticklabels()[-1].set_fontweight("bold")
    a.set_ylim(-0.55, 4.55)
    vals = [0.0]
    for j, (label, r) in enumerate(rows):
        y = len(rows) - j - 1
        mean, low, high = [r[k] * 100 for k in ("mean", "low", "high")]
        vals.extend((low, high))
        color = INK if j == 4 else BLUE
        a.hlines(y, low, high, color=color, lw=1.3, alpha=0.92)
        a.vlines([low, high], y - 0.095, y + 0.095, color=color, lw=0.85)
        a.plot(mean, y, "D" if j == 4 else "o", color=color, markersize=4.8 if j == 4 else 4)
    pad = max(0.2, 0.1 * (max(vals) - min(vals)))
    a.set_xlim(min(vals) - pad, max(vals) + pad)
    a.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5, min_n_ticks=3))
    a.set_xlabel("Area difference (percentage points)")
    z = 100 * np.array(rows[-1][1]["by_discovery"])
    x = np.arange(len(z))
    b.axhline(0, color=GRAY, lw=0.8, ls="--")
    b.axhline(z.mean(), color=OCHRE, lw=1.15)
    b.vlines(x, 0, z, color="#89A5B0", lw=1.0)
    b.scatter(x, z, s=18, color=BLUE, edgecolor="white", lw=0.4, zorder=4)
    b.set_xlim(-0.65, len(z) - 0.35)
    b.set_xticks(x)
    b.tick_params(axis="x", labelsize=7)
    b.set_xlabel("Search ID")
    b.set_ylabel("Area difference (pp)", labelpad=3)
    b.grid(axis="y", color=GRID, linewidth=0.6)
    b.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5, min_n_ticks=3))
    b.margins(y=0.14)
    finish(fig, folder, "contrasts")


def reuse(s, folder):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.65), sharey=True)
    fig.subplots_adjust(left=0.109, bottom=0.25, top=0.835, right=0.965, wspace=0.145)
    hs = [2048, 4096, 8192, 16384, 32768, 65536]
    x = np.arange(len(hs))
    for m, ax in zip(("raw", "idea"), axes, strict=True):
        ax.set_title("IDEA-style rules" if m == "idea" else "Raw history", pad=7)
        ax.grid(axis="y", linewidth=0.6, color=GRID)
        ax.axhline(0, lw=0.8, ls="--", color=GRAY)
        ax.axvline(1, lw=0.9, ls=":", color=OCHRE)
        e = [s[m][str(h)]["delta"] for h in hs]
        avg, lo, hi = [[100 * r[k] for r in e] for k in ("mean", "low", "high")]
        ax.fill_between(x, lo, hi, color=BLUE, alpha=0.12, lw=0)
        ax.plot(x, avg, color=BLUE, marker="o", ms=3.5, lw=1.3)
        ax.scatter(
            [1], [avg[1]], marker="D", s=29, zorder=4, facecolor=OCHRE, edgecolor="white", lw=0.6
        )
        ax.set_xticks(x, ["2", "4", "8", "16", "32", "64"])
        ax.set_xlim(-0.23, 5.23)
        ax.set_xlabel("Deployments (multiples of 1,024)")
        ax.margins(y=0.12)
    axes[0].set_ylabel("Area difference (pp)")
    finish(fig, folder, "reuse")


def render(panel, sensitivity, folder):
    curves(panel, folder)
    contrasts(panel, folder)
    reuse(sensitivity, folder)


if __name__ == "__main__":
    render(load("results/primary.json"), load("results/readout.json"), Path("paper/figures"))
