import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from matplotlib import pyplot as plt

from study.files import put, read
from study.paperfig import blue, grey, grid, navy, teal, warm


def draw():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "axes.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": grid,
            "text.color": navy,
            "axes.labelcolor": navy,
            "axes.axisbelow": True,
            "xtick.color": grey,
            "ytick.color": grey,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "pdf.fonttype": 42,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.3, 2.68), gridspec_kw={"width_ratios": [1.04, 1]})
    fig.subplots_adjust(left=0.073, bottom=0.21, right=0.981, top=0.765, wspace=0.32)
    cases = read("tables/order_reversals.csv")
    source = []
    for x, n, names in [(0, "20", ["Opus", "Sonnet"]), (1.9, "16", ["sol", "terra"])]:
        c = next(z for z in cases if z["n"] == n)
        source.append(c)
        a.text(x + 0.5, 119, f"{n} requests", weight="bold", fontsize=7.3, color=grey, ha="center")
        for s, lab, color, marker, off in [
            ("first", names[0], teal, "o", 0),
            ("second", names[1], warm, "s", 1),
        ]:
            y = [100 * int(c[s + i]) / int(n) for i in ("_a", "_b")]
            a.plot([x, x + 1], y, color=color, marker=marker, lw=1.7, ms=5.3, zorder=5)
            a.text(
                x + off + (0.075 if off == 0 else -0.075),
                99,
                lab,
                ha="left" if off == 0 else "right",
                va="center",
                color=color,
                weight="bold",
                fontsize=7.3,
            )
    a.set_xticks([0, 1, 1.9, 2.9], ["3", "19", "4", "13"])
    a.set_xlim(-0.24, 3.14)
    a.set_ylim(-5, 115)
    a.set_yticks([0, 25, 50, 75, 100])
    a.axvline(1.45, lw=0.8, color=grid)
    a.grid(axis="y", color=grid, lw=0.6)
    a.set_ylabel("Joint service (%)")
    a.set_xlabel("Epoch on each board")
    data = read("tables/order_zero_splits.csv")
    x, y = np.array([[int(r[k]) for r in data] for k in ["extra_zeros", "misses_saved"]])
    b.axhline(0, lw=0.8, color=navy)
    b.axvline(0, lw=0.8, color=navy)
    b.scatter(x[1:], y[1:], s=9, color=blue, alpha=0.45, edgecolors="none", label="256 re-splits")
    b.scatter(
        [x[0]],
        [y[0]],
        s=50,
        marker="D",
        linewidth=0.8,
        color=warm,
        edgecolors="white",
        label="Fixed split",
        zorder=4,
    )
    b.set_xlim(min(x) - 2, max(x) + 2)
    b.set_ylim(-9, 19)
    b.set_yticks([-5, 0, 5, 10, 15])
    b.set_xlabel("Additional zero-service mornings")
    b.set_ylabel("Half misses avoided", labelpad=2)
    b.legend(
        frameon=False,
        ncol=2,
        fontsize=7,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.01),
        borderpad=0,
        handlelength=1,
    )
    for ax, label in [
        (a, "A   Opposite results on matched calendars"),
        (b, "B   Cost of a lower half-miss count"),
    ]:
        ax.set_title(label, loc="left", fontsize=8.45, weight="bold", pad=23, color=navy)
    put("figures/source/reversal_examples.csv", source)
    put("figures/source/zero_trade.csv", data)
    for ext in ("pdf", "png"):
        fig.savefig(
            "figures/paper_calendar." + ext,
            dpi=375,
            facecolor="white",
            metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else {},
        )
    plt.close(fig)
