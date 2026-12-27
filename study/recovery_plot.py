import matplotlib as mpl

mpl.use("Agg")
import numpy as np
from matplotlib import pyplot as plt

from .files import put, read
from .paperfig import blue, grey, grid, navy, teal, warm


def draw():
    rows = read("tables/recovery_floors.csv")
    put("figures/source/recovery_curve.csv", rows)
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "xtick.labelsize": 7.7,
            "ytick.labelsize": 7.7,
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
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.3, 2.69), gridspec_kw={"width_ratios": [1.09, 1.0]})
    fig.subplots_adjust(left=0.084, right=0.974, bottom=0.195, top=0.78, wspace=0.21)
    z = [rows[0]] + rows
    col = lambda s: np.array([int(e[s]) for e in z])
    x = np.r_[0, [100 * float(t["floor"]) for t in rows]]
    y = col("recorded") / 19.2
    a.set_title(
        "A    Which formation misses less often?", fontsize=9, loc="left", fontweight="bold", pad=23
    )
    a.axhline(0, lw=0.8, color=navy)
    a.fill_between(
        x,
        col("moments_lo") / 19.2,
        col("moments_hi") / 19.2,
        step="pre",
        color="#cedee7",
        label="Allowed by two moments",
    )
    a.step(x, y, where="pre", color=teal, lw=1.65, label="Recorded")
    a.axvline(100 * 4 / 15, ymin=0.55, ymax=0.86, ls=":", lw=0.9, c=navy)
    a.plot([50], [-169 / 19.2], "o", color=warm, mec="white", mew=0.5, ms=5, zorder=8)
    a.set(
        xlim=(0, 100),
        ylim=(-60, 12),
        xticks=[0, 20, 40, 60, 80, 100],
        yticks=[-60, -40, -20, 0, 10],
    )
    a.text(26.67, -24, "4/15", color=navy, ha="center", size=8.1)
    a.grid(axis="y", color=grid, lw=0.55)
    a.set_xlabel("Required share of requests (%)")
    a.set_ylabel("Miss rate gap (pp)", labelpad=3)
    a.legend(
        loc="lower left",
        bbox_to_anchor=(-0.03, 1.02),
        fontsize=7.4,
        frameon=False,
        handlelength=1.4,
        ncol=2,
        handletextpad=0.45,
        columnspacing=1,
        borderpad=0,
    )
    b.set_title(
        "B    What survives at a 50% target?", fontsize=9, loc="left", fontweight="bold", pad=23
    )
    b.text(0, 1.079, "Fewer coordinator misses", transform=b.transAxes, size=7.4, color=teal)
    b.text(1, 1.079, "More", transform=b.transAxes, size=7.4, color=warm, ha="right")
    b.axvline(0, c=navy, lw=0.9)
    b.set(xlim=(-410, 92), ylim=(-0.32, 2.95), xticks=[-400, -300, -200, -100, 0, 50], yticks=[])
    b.spines["left"].set_visible(False)
    b.grid(axis="x", lw=0.45, color=grid)
    c = next(r for r in rows if r["endpoint"] == "1/2")
    for i, (name, label, color) in enumerate(
        [
            ("moments", "Mean and variance", blue),
            ("with_zero", "Also keep zeros", teal),
            ("recorded", "Session counts", warm),
        ]
    ):
        lo, hi = [int(c[name])] * 2 if i == 2 else [int(c[name + s]) for s in ("_lo", "_hi")]
        b.hlines(2 - i, lo, hi, lw=2.6, color=color)
        b.scatter(
            [lo, hi],
            [2 - i, 2 - i],
            s=17,
            color=color,
            edgecolors="white",
            linewidth=0.55,
            zorder=5,
        )
        b.text(-398, 2.32 - i, label, va="center", size=7.6)
        b.text(
            74,
            2.32 - i,
            (str(lo) + " to " + f"{hi:+}" if i != 2 else str(lo)).replace("-", "−"),
            va="center",
            ha="right",
            fontweight="bold",
            color=color,
            size=7.6,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.1),
        )
    b.set_xlabel("Difference in misses per 1,920 mornings")
    for ext in ("pdf", "png"):
        fig.savefig(
            "figures/paper_recovery." + ext,
            dpi=360,
            facecolor="white",
            metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else {},
        )
    plt.close(fig)


if __name__ == "__main__":
    draw()
