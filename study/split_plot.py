import matplotlib as mpl
import numpy as np

from .files import put, read
from .paperfig import blue, grey, grid, navy, teal, warm

mpl.use("Agg")
from matplotlib import pyplot as plt


def draw():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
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
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.3, 2.58), gridspec_kw={"width_ratios": [1.02, 1]})
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.21, top=0.81, wspace=0.34)
    a.set_title("A   Calibration history", loc="left", fontsize=9, pad=18, fontweight="bold")
    b.set_title(
        "B   Service trade-off across splits", loc="left", fontsize=9, pad=18, fontweight="bold"
    )
    for ax in [a, b]:
        ax.grid(axis="x", color=grid, lw=0.54)
    a.axvline(0, color=navy, lw=0.85)
    src = []
    for j, (s, c, m, l) in enumerate(
        [("any_zero", teal, "o", "Zero observed (15)"), ("no_zero", warm, "s", "No zero (81)")]
    ):
        for i, k in enumerate(["beta_binomial", "hurdle", "empirical"]):
            r = next(
                x
                for x in read("tables/zero_scores.csv")
                if x["formation"] == "coordinator"
                and x["metric"] == "rps"
                and x["method"] == k
                and x["stratum"] == s
                and x["comparator"] == "binomial"
            )
            src.append(r)
            y = 2 - i + (0.11 if j == 0 else -0.11)
            lo, z, hi = [float(r[t]) * 1e3 for t in ("p025", "delta", "p975")]
            a.hlines(y, lo, hi, lw=1.4, color=c)
            a.scatter([z], [y], color=c, marker=m, zorder=3, s=15, label=l if i == 0 else None)
    a.set_xlim(-82, 14)
    a.set_ylim(-0.5, 2.5)
    a.set_yticks([0, 1, 2], ["Histogram", "Hurdle", "Beta-binomial"])
    a.set_xlabel("RPS minus binomial  ×  1,000")
    a.legend(
        frameon=False,
        ncol=2,
        fontsize=6.9,
        loc="lower left",
        bbox_to_anchor=(-0.025, 1.015),
        borderpad=0,
        handletextpad=0.38,
        columnspacing=0.75,
        handlelength=0.9,
    )
    data = read("tables/split_trade_splits.csv")
    x, y = np.array([[int(r[k]) for r in data] for k in ["requests_lost", "misses_saved"]])
    b.axhline(0, lw=0.85, color=navy)
    b.scatter(x[1:], y[1:], s=8, color=blue, alpha=0.47, edgecolors="none", label="256 re-splits")
    b.scatter(
        [x[0]],
        [y[0]],
        s=52,
        marker="D",
        linewidth=0.8,
        color=warm,
        edgecolors="white",
        label="Fixed split",
        zorder=4,
    )
    b.set_xlim(0, 610)
    b.set_ylim(-9, 19)
    b.set_yticks([-5, 0, 5, 10, 15])
    b.set_xlabel("Fewer requests completed")
    b.set_ylabel("Missed mornings avoided", labelpad=2)
    b.legend(
        frameon=False,
        ncol=2,
        fontsize=7,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.015),
        borderpad=0,
        handlelength=1,
    )
    put("figures/source/calibration_groups.csv", src)
    put("figures/source/choice_splits.csv", data)
    for ext in ("pdf", "png"):
        fig.savefig(
            "figures/decision_stress." + ext,
            dpi=360,
            facecolor="white",
            metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else {},
        )
    plt.close(fig)


if __name__ == "__main__":
    draw()
