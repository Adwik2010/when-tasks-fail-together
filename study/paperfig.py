import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from .files import put, read

navy = "#102e48"
teal = "#007470"
warm = "#b23d21"
blue = "#315DA0"
grey = "#536374"
grid = "#d4dee5"


def draw():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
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

    def savefig(f, k):
        for ext in ["pdf", "png"]:
            f.savefig(
                "figures/paper_" + k + "." + ext,
                dpi=360,
                facecolor="white",
                metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else {},
            )
        plt.close(f)

    root = Path("figures/source")
    root.mkdir(parents=True, exist_ok=True)
    ex = next(
        z
        for z in map(json.loads, Path("audit/alignment_witnesses.jsonl").read_text().splitlines())
        if z["arm"] == "deepseek" and z["wid"].endswith("080f10d5") and z["scheme"] == "conflict"
    )
    orig = {
        x["slot"]: x["binary_ordered"]
        for x in read("tables/primary_columns.csv")
        if x["arm"] == ex["arm"] and x["wid"] == ex["wid"]
    }
    ds = [
        list(orig[k] for k in ex["slots"]),
        ex["hypothetical"]["half_same_A_hi"]["binary_ordered"],
    ]
    put(
        root / "paper_example.csv",
        [
            dict(slot=k, arm=ex["arm"], wid=ex["wid"], recorded=x, constructed=y)
            for k, x, y in zip(ex["slots"], *ds)
        ],
    )
    f = plt.figure(figsize=(6.75, 1.66))
    for h, (title, data) in enumerate(
        zip(["Recorded session scores", "Compatible rearrangement"], ds)
    ):
        left = 0.007 + 0.512 * h
        ax = f.add_axes([left, 0.035, 0.473, 0.945])
        ax.axis("off")
        ax.set(xlim=(-1, 11.8), ylim=(4.88, -1.88))
        ax.text(-0.92, -1.31, chr(65 + h) + "   " + title, weight="bold", size=9, va="center")
        ax.text(10.2, -0.38, "Total", ha="center", color=grey, size=7.4)
        ax.text(-0.46, 3.9, "Σ", ha="center", va="center", color=grey, weight="bold")
        for j, col in enumerate(data):
            ax.text(j + 0.49, -0.38, str(j + 1), ha="center", va="center", color=grey, size=7.4)
            assert sum(map(int, col)) == sum(map(int, ds[0][j]))
            for i, t in enumerate(col):
                changed = h and ds[0][j][i] != t
                ax.add_patch(
                    Rectangle(
                        (j + 0.065, i + 0.065),
                        0.87,
                        0.87,
                        facecolor=teal if t == "1" else "#e8edf1",
                        edgecolor=warm if changed else "none",
                        lw=1.4,
                    )
                )
                ax.text(
                    j + 0.5,
                    i + 0.50,
                    t,
                    ha="center",
                    va="center",
                    size=7.6,
                    color="white" if t == "1" else grey,
                )
            ax.text(
                j + 0.5,
                3.9,
                str(sum(map(int, col))),
                ha="center",
                va="center",
                size=8,
                weight="bold",
            )
        ax.plot([0.04, 8.96], [3.24, 3.24], color=grid, lw=0.8)
        for i, row in enumerate(zip(*data)):
            total = sum(map(int, row))
            ax.text(-0.46, i + 0.5, str(i + 1), ha="center", va="center", size=7.4, color=grey)
            ax.text(
                10.2,
                i + 0.5,
                str(total),
                ha="center",
                va="center",
                size=9,
                weight="bold",
                color=warm if total < 5 else navy,
            )
            if total < 5:
                ax.text(10.86, i + 0.5, "miss", size=6.8, va="center", color=warm)
    savefig(f, "example")
    f = plt.figure(figsize=(6.75, 2.35))
    rows = [z for z in read("tables/cells.csv") if z["frame"] == "primary"]
    put(root / "paper_evidence.csv", rows)
    ax = f.add_axes([0.125, 0.218, 0.322, 0.624])
    for i, (name, arm) in enumerate(
        [
            ("Opus", "cc"),
            ("GLM", "glm"),
            ("DeepSeek", "deepseek"),
            ("Kimi", "kimi"),
            ("GPT", "codex"),
        ]
    ):
        sub = [x for x in rows if x["arm"] == arm]
        for j, r in enumerate(sorted(sub, key=lambda x: float(x["delta"]))):
            val = float(r["delta"]) * 1e4
            ax.scatter(
                val,
                i + (j - (len(sub) - 1) / 2) * 0.074,
                color=warm if r["wid"].endswith("6c4c1d2f") else blue,
                marker="D" if r["wid"].endswith("6c4c1d2f") else "o",
                s=12,
                zorder=3,
                alpha=0.85,
            )
        ax.text(-275, i, name, ha="right", va="center", size=7.2)
    ax.axvline(0, color=grey, lw=0.7)
    ax.grid(axis="x", color=grid, lw=0.5)
    ax.spines["left"].set_visible(False)
    ax.set(
        ylim=(4.55, -0.6),
        xlim=(-220, 1850),
        xticks=[0, 500, 1000, 1500],
        yticks=[],
        xlabel="Excess variance (pp²)",
    )
    f.text(0.01, 0.923, "A   Within-condition variation", weight="bold", size=8.8)
    ax.text(760, 0.25, "◆ 6c4c1d2f", color=warm, size=7.6)
    ax = f.add_axes([0.609, 0.218, 0.367, 0.624])
    floors = [r for r in read("tables/delivery_floors.csv") if r["arm"] == "all"]
    put(root / "paper_floors.csv", floors)
    xx = [0] + [100 * float(v["upper_floor"]) for v in floors]
    yy = [100 * float(v["gap"]) for v in floors]
    ax.axhline(0, color=grey, lw=0.7)
    ax.stairs(yy, xx, color=navy, lw=1.1, baseline=None)
    for a, b, h in zip(xx, xx[1:], yy):
        ax.fill_between([a, b], [0, 0], [h, h], color=teal if h > 0 else warm, alpha=0.18, lw=0)
    for x, y, h, label in [(50, 5.456, 6.6, "50%"), (60, -2.306, -1.55, "60%")]:
        ax.scatter(x, y, c=teal if y > 0 else warm, s=22, zorder=3)
        ax.text(
            x + 3, h, label, va="center", size=7.3, color=teal if y > 0 else warm, weight="bold"
        )
    ax.set(
        xlim=(0, 100),
        ylim=(-7.8, 7.8),
        xticks=[0, 25, 50, 75, 100],
        yticks=[-6, -3, 0, 3, 6],
        xlabel="Required full credit (%)",
        ylabel="Shortfall gap (pp)",
    )
    f.text(0.543, 0.923, "B   Same sessions, different floors", weight="bold", size=8.8)
    savefig(f, "evidence")
    f = plt.figure(figsize=(6.75, 2.16))
    data = [
        r
        for r in read("tables/alignment_bounds.csv")
        if r["arm"] == "all" and r["frame"] == "primary"
    ]
    put(root / "paper_intervals.csv", data)
    ax = f.add_axes([0.185, 0.23, 0.266, 0.59])
    for i, r in enumerate(data + [data[1]]):
        k = "half_" if i < 3 else "half_same_A_"
        l, h = [100 * float(r[k + x]) for x in ["lo", "hi"]]
        ax.plot([l, h], [i, i], color=blue if i == 0 else teal, lw=3.8, solid_capstyle="round")
        ax.scatter(20, i, color=navy, edgecolors="white", linewidths=0.6, s=23, zorder=4)
    ax.axvline(20, color=navy, ls=":", lw=0.6)
    ax.set(
        yticks=range(4),
        yticklabels=["Task totals", "+ shared files", "+ claims¹", "+ variance¹"],
        xlim=(6, 26),
        ylim=(3.48, -0.46),
        xticks=[8, 12, 16, 20, 24],
        xlabel="Miss rate (%)",
    )
    ax.grid(axis="x", color=grid, lw=0.6)
    f.text(0.012, 0.92, "A   What the summaries allow", weight="bold", size=8.7)
    pol = [
        v
        for v in read("tables/policy_decision.csv")
        if v["endpoint"] == "credit" and v["support"] == "strict_pair"
    ]
    put(root / "paper_pairs.csv", pol)
    ax = f.add_axes([0.667, 0.23, 0.314, 0.59])
    for i, z in enumerate(pol):
        l, h, p = [100 * float(z[k]) for k in ["block_lo", "block_hi", "observed"]]
        ax.plot([l, h], [i, i], color=teal if l < 0 else warm, lw=3.8, solid_capstyle="round")
        ax.scatter(p, i, color=navy, s=23, edgecolors="white", linewidths=0.6, zorder=4)
        ax.scatter(
            100 * float(z["product"]),
            i - 0.14,
            marker="v",
            facecolor="white",
            s=24,
            edgecolors=navy,
            linewidths=1,
            zorder=5,
        )
    ax.axvline(0, color=navy, lw=0.8)
    ax.grid(axis="x", color=grid, lw=0.6)
    ax.set(
        yticks=range(3),
        yticklabels=["Fixed 2 (8)", "Guidance (8)", "Serial (7)"],
        xlim=(-20, 63),
        ylim=(2.47, -0.46),
        xticks=[-20, 0, 20, 40, 60],
        xlabel="Change vs. native (pp)",
    )
    f.text(0.515, 0.92, "B   GLM policy rankings at 50%", weight="bold", size=8.7)
    savefig(f, "intervals")
