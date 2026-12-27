from pathlib import Path

import matplotlib as mpl
import numpy as np

from .files import put, read

mpl.use("Agg")
from matplotlib import pyplot as plt

from .paperfig import blue, grey, grid, navy, teal, warm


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
    root = Path("figures/source")
    root.mkdir(parents=True, exist_ok=True)

    def save(f, key, src):
        put(root / (key + ".csv"), src)
        for ext in ("pdf", "png"):
            f.savefig(
                "figures/" + key + "." + ext,
                dpi=360,
                facecolor="white",
                metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else {},
            )
        plt.close(f)

    a = read("tables/clinic_cells.csv")
    table = {r["group"]: r for r in read("tables/clinic_summary.csv")}
    mechanisms = sorted(set((int(r["n"]), r["mechanism"]) for r in a))
    assert len(mechanisms) == len(set(n for n, t in mechanisms)) == 12
    source = []
    figs, axes = plt.subplots(1, 2, figsize=(7.2, 2.42), gridspec_kw={"width_ratios": [1.1, 1.0]})
    figs.subplots_adjust(left=0.079, right=0.971, bottom=0.225, top=0.77, wspace=0.28)
    ax, bx = axes
    for a1 in axes:
        a1.axhline(0, color=navy, lw=0.9)
        a1.grid(axis="y", lw=0.5, color=grid)
        a1.set_xticks(range(12), labels=[str(n) for n, v in mechanisms])
        a1.set_xlim(-0.55, 11.55)
        a1.set_xlabel("Urgent requests per morning")
    ax.set_title(
        "A   Excess variance  (percentage points²)", fontsize=8.6, loc="left", weight="bold", pad=20
    )
    bx.set_title(
        "B   Forecast error minus product bound", fontsize=8.6, loc="left", weight="bold", pad=20
    )
    scores = read("tables/score_certificate_cells.csv")
    for j, (f, c, t, mark) in enumerate(
        [("coordinator", teal, "Coordinator", "o"), ("team", warm, "Team", "s")]
    ):
        for i, (n, wid) in enumerate(mechanisms):
            r = table[f + " " + wid]
            lo, hi = 1e4 * float(r["lower"]), 1e4 * float(r["upper"])
            sel = [
                z
                for z in scores
                if z["mechanism"] == wid and z["mode"] == "ten_shot" and z["formation"] == f
            ]
            assert len(sel) == 8
            gap = 1e3 * np.mean([float(z["empirical"]) - float(z["bound"]) for z in sel])
            source.append(
                dict(
                    mechanism=wid,
                    requests=n,
                    formation=f,
                    lower_pp2=lo,
                    upper_pp2=hi,
                    empirical_minus_hindsight_bound_times_1000=gap,
                    cells=8,
                    history_sessions=160,
                    scored_holdout=80,
                )
            )
            x = i + (-0.145 if not j else 0.145)
            ax.vlines(x, lo, hi, lw=2.4, color=c, alpha=0.72)
            ax.scatter(
                [x], [hi], s=8, color="white", edgecolor=c, linewidth=0.75, marker=mark, zorder=5
            )
            ax.scatter([x], [lo], s=14, color=c, marker=mark, zorder=5, label=t if i == 0 else None)
            bx.vlines(x, 0, gap, lw=0.8, color=c)
            bx.scatter([x], [gap], s=14, color=c, marker=mark, zorder=5)
    ax.legend(
        ncol=2,
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.03, 1.0),
        handlelength=1,
        fontsize=7.7,
        borderpad=0.06,
    )
    bx.text(
        0.005,
        1.057,
        "RPS × 1,000   ·   negative favors session history",
        color=grey,
        fontsize=7.35,
        transform=bx.transAxes,
    )
    ax.margins(y=0.09)
    bx.margins(y=0.12)
    save(figs, "replication", source)
    src = []
    stats = read("tables/score_certificate.csv")
    f, axs = plt.subplots(1, 2, figsize=(7.15, 2.6))
    f.subplots_adjust(left=0.073, right=0.972, bottom=0.208, top=0.80, wspace=0.25)
    for j, (arm, ax) in enumerate(zip(["coordinator", "team"], axs)):
        ax.set_title(
            ("A   Single coordinator" if j == 0 else "B   Peer team"),
            fontsize=9,
            fontweight="bold",
            loc="left",
            pad=19,
        )
        for method, col, dx, label in [
            ("empirical", teal, -0.08, "Session histogram"),
            ("beta_binomial", blue, 0.08, "Beta-binomial"),
        ]:
            for i, k in enumerate(["bound", "dual_1", "dual_5", "dual_10", "any_mean"]):
                row = next(
                    x
                    for x in stats
                    if x["comparator"] == k
                    and x["method"] == method
                    and x["formation"] == arm
                    and x["mode"] == "ten_shot"
                    and x["system"] == "all"
                )
                src.append(row)
                z, lo, hi = [1000 * float(row[m]) for m in ["minus_floor", "p025", "p975"]]
                ax.vlines(i + dx, lo, hi, lw=1.3, color=col)
                ax.scatter(
                    i + dx,
                    z,
                    s=16,
                    color=col,
                    label=label if i == 0 else None,
                    zorder=5,
                    marker="o" if dx < 0 else "D",
                )
        ax.axhline(0, lw=0.8, color=navy)
        ax.grid(axis="y", lw=0.45, color=grid)
        ax.set_xlim(-0.5, 4.5)
        ax.set_ylim(-17, 13)
        ax.set_xticks(range(5), labels=["0", "±1", "±5", "±10", "Free"])
        ax.set_xlabel("Allowed change in mean (percentage points)")
        if j == 0:
            ax.set_ylabel("RPS minus bound × 1,000")
        ax.legend(
            frameon=False,
            ncol=2,
            fontsize=7.2,
            bbox_to_anchor=(-0.02, 1.0),
            borderpad=0,
            loc="lower left",
            handlelength=1,
        )
    save(f, "mean_sensitivity", src)


if __name__ == "__main__":
    draw()
