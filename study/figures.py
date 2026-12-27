import collections
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

from .files import put, read

navy = "#142E44"
teal = "#007D78"
red = "#B54429"
gray = "#607285"
line = "#D8E2E9"
blue = "#486BA4"
muted = "#E5EAEE"
names = {
    "cc": "Opus 5",
    "glm": "GLM-5.3",
    "deepseek": "DeepSeek",
    "kimi": "Kimi-K3",
    "codex": "GPT-5.6-sol",
    "all": "Pooled",
}
arms = list(names)[:-1]


def sty():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": navy,
            "axes.labelcolor": navy,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": line,
            "axes.titleweight": "bold",
            "xtick.color": gray,
            "ytick.color": gray,
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.axisbelow": True,
            "axes.titlelocation": "left",
        }
    )


def head(f, num, title, sub):
    f.text(0.052, 0.946, "0" + str(num), fontsize=17, color=teal, weight="bold")
    f.text(0.097, 0.946, title, fontsize=18, weight="bold")
    f.text(0.052, 0.907, sub, fontsize=10.8, color=gray)
    f.add_artist(Line2D([0.052, 0.954], [0.885, 0.885], transform=f.transFigure, color=line, lw=1))


def done(f, name, notes):
    f.text(0.052, 0.043, notes, fontsize=9.1, linespacing=1.45, color=gray, va="center")
    for ext in ["pdf", "png"]:
        f.savefig(
            "figures/" + name + "." + ext,
            facecolor="white",
            dpi=320,
            metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else {},
        )
    plt.close(f)


def axis(ax, grid="x"):
    ax.spines["left"].set_visible(False)
    ax.grid(axis=grid, color=line, lw=0.7)


def symbols():
    return [
        Line2D([], [], color=teal, lw=2.5, label="Observed"),
        Line2D([], [], color=red, lw=2, ls="--", label="Matched reference"),
    ]


def fn(x, k):
    return float(x[k])


def draw():
    sty()
    Path("figures/source").mkdir(parents=True, exist_ok=True)
    sums = {x["frame"]: x for x in read("tables/summary.csv")}
    sys = {x["arm"]: x for x in read("tables/systems.csv") if x["frame"] == "primary"}
    sys["all"] = sums["primary"]
    P = sys["all"]
    tbl = [x for x in read("tables/cells.csv") if x["frame"] == "primary"]
    pmf = [x for x in read("tables/distributions.csv") if x["frame"] == "primary"]
    ordered = arms + ["all"]
    put("figures/source/f1_variances.csv", [dict(**(sys[k] | {"arm": k})) for k in ordered])
    cdf = []
    for arm in arms:
        sub = [x for x in pmf if x["arm"] == arm]
        for x in sorted(set(float(z["fraction"]) for z in sub)):
            mass = [
                sum(float(z[k]) for z in sub if float(z["fraction"]) <= x) / int(sys[arm]["cells"])
                for k in ["observed_mass", "reference_mass"]
            ]
            cdf.append(dict(arm=arm, fraction=x, observed=mass[0], reference=mass[1]))
        assert np.allclose(mass, 1)
    put("figures/source/f1_cdf.csv", cdf)
    f = plt.figure(figsize=(13, 8.2))
    head(
        f,
        1,
        "Completion distributions at the same task success rates",
        "Primary  /  Native medium   •   34 cells across 10 workloads   •   Three repeated sessions per cell   •   Full credit only",
    )
    gs = f.add_gridspec(
        2, 3, left=0.072, right=0.952, bottom=0.153, top=0.79, wspace=0.33, hspace=0.55
    )
    f.legend(
        handles=symbols(),
        frameon=False,
        ncol=2,
        loc="center",
        bbox_to_anchor=(0.80, 0.851),
        fontsize=10,
    )
    f.text(
        0.052,
        0.844,
        "A    Cumulative share of sessions at or below each delivery fraction",
        fontsize=11.5,
        weight="bold",
    )
    for i, arm in enumerate(arms):
        ax = f.add_subplot(gs[i // 3, i % 3])
        axis(ax, "both")
        sub = [q for q in cdf if q["arm"] == arm]
        for key, color, ls, lw in [("reference", red, "--", 1.9), ("observed", teal, "-", 2.3)]:
            ax.step(
                [100 * x["fraction"] for x in sub],
                [100 * x[key] for x in sub],
                where="post",
                lw=lw,
                c=color,
                ls=ls,
            )
        ax.set(
            xlim=(-1, 102), ylim=(-2, 103), xticks=[0, 25, 50, 75, 100], yticks=[0, 25, 50, 75, 100]
        )
        ax.set_title(names[arm], pad=9)
        ax.text(
            1,
            1.05,
            sys[arm]["cells"] + " cells · " + sys[arm]["trials"] + " runs",
            transform=ax.transAxes,
            ha="right",
            color=gray,
            fontsize=9.3,
        )
        if i % 3 == 0:
            ax.set_ylabel("Cumulative share (%)")
        ax.set_xlabel("Tasks with full credit (%)")
    ax = f.add_subplot(gs[1, 2])
    axis(ax)
    ax.set_title("B    Within-cell variance", pad=9)
    for i, k in enumerate(ordered):
        x = [fn(sys[k], j) * 10000 for j in ["V_ind", "V_obs"]]
        ax.plot(x, [i, i], color="#ABBCC6", lw=2.3)
        ax.scatter(x[0], i, s=42, c="white", edgecolor=red, linewidth=1.8, zorder=3)
        ax.scatter(x[1], i, s=39, c=teal, marker="D", zorder=4)
    ax.set(
        yticks=range(6),
        yticklabels=[names[k] for k in ordered],
        xlim=(0, 410),
        ylim=(5.6, -0.6),
        xlabel="Percentage points squared",
    )
    ax.axhline(4.5, color=line)
    ax.get_yticklabels()[-1].set_weight("bold")
    done(
        f,
        "01_completion",
        "A  Exact Poisson-binomial counts at the observed task margins are converted to fractions and averaged equally over each system’s cells.\nB  Diamonds show observed sample variance. Circles show the sum of sample task variances divided by n². Pooled estimates weight systems equally.",
    )
    draws = read("draws/primary_permutations.csv")
    put("figures/source/f2_cells.csv", tbl)
    put(
        "figures/source/f2_null.csv",
        [{"draw": x["draw"], "delta_pp2": 10000 * fn(x, "delta")} for x in draws],
    )
    put("figures/source/f2_systems.csv", [sys[k] | dict(arm=k) for k in ordered])
    put("figures/source/f2_leave_out.csv", read("tables/leave_out.csv"))
    f = plt.figure(figsize=(13.3, 8.65))
    head(
        f,
        2,
        "Excess variance varies sharply across workloads",
        "Primary  /  Observed minus task-independent variance in percentage points squared   •   Positive values indicate greater dispersion",
    )
    ax = f.add_axes([0.145, 0.166, 0.425, 0.615])
    wids = sorted(set(x["wid"] for x in tbl))
    mat = np.full((len(wids), 5), np.nan)
    for x in tbl:
        mat[wids.index(x["wid"]), arms.index(x["arm"])] = fn(x, "delta") * 1e4
    cm = LinearSegmentedColormap.from_list(
        "diff", [(0, red), (0.50, "#F5F5EF"), (0.695, "#198782"), (1, "#003F43")]
    )
    cm.set_bad("#E4E9ED")
    norm = TwoSlopeNorm(vmin=-130, vcenter=0, vmax=950)
    ax.imshow(mat, aspect="auto", cmap=cm, norm=norm)
    for i, row in enumerate(mat):
        for j, v in enumerate(row):
            label = "—" if np.isnan(v) else f"{v:+,.0f}" if abs(v) > 0.5 else "0"
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color=gray if np.isnan(v) else "white" if v > 319 or v < -94 else navy,
                size=10.4,
                weight="bold" if abs(v) > 250 else "normal",
            )
    ticks = [w[-8:] + "   ·   " + str(next(x["n"] for x in tbl if x["wid"] == w)) for w in wids]
    ax.set(
        yticks=range(10), yticklabels=ticks, xticks=range(5), xticklabels=[names[k] for k in arms]
    )
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", labelsize=9.3, pad=8)
    ax.tick_params(axis="y", labelsize=10, pad=7)
    ax.set_xticks(np.arange(0.5, 5), minor=True)
    ax.set_yticks(np.arange(0.5, 10), minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="minor", color="white", linewidth=2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    f.text(0.052, 0.837, "A    Each workload and system", weight="bold", size=12)
    f.text(0.054, 0.795, "ID  ·  tasks", size=9, color=gray)
    for txt in ax.get_yticklabels():
        if "6c4c1d2f" in txt.get_text():
            txt.set_weight("bold")
            txt.set_color(teal)
    f.text(
        0.054,
        0.114,
        "Leaving out 6c4c1d2f lowers the pooled ratio from 2.33 to 1.58.",
        size=10.4,
        weight="bold",
    )
    ax = f.add_axes([0.665, 0.565, 0.285, 0.226])
    axis(ax, "y")
    u = np.array([fn(x, "delta") for x in draws]) * 1e4
    ax.hist(
        u,
        bins=np.arange(-70, 151, 5),
        weights=np.ones(len(u)) * 100 / len(u),
        color=blue,
        edgecolor="white",
        lw=0.5,
    )
    ax.axvline(0, color=navy, lw=1)
    ax.axvline(fn(P, "delta") * 1e4, color=red, lw=2.5)
    ax.set(xlabel="Excess variance (pp²)", ylabel="Draws (%)", xlim=(-70, 151))
    ax.set_title("B    Conditional reference", pad=13)
    ax.text(
        0.9,
        0.84,
        "Observed 135.7\n0 of 10,000 as high",
        ha="right",
        transform=ax.transAxes,
        color=red,
        size=9.5,
        weight="bold",
    )
    ax = f.add_axes([0.673, 0.16, 0.273, 0.248])
    axis(ax)
    ax.set_title("C    System estimates", pad=11)
    for i, k in enumerate(ordered):
        z = fn(sys[k], "delta") * 1e4
        ax.plot([0, z], [i, i], lw=2, color=teal if z > 0 else red)
        ax.scatter(
            z,
            i,
            c=navy if k == "all" else teal if z > 0 else red,
            s=57,
            marker="D" if k == "all" else "o",
            zorder=3,
        )
        ax.text(max(6, z) + 9, i, f"{z:+.1f}", va="center", fontsize=9.5)
    ax.set(
        xlim=(-30, 310),
        ylim=(5.6, -0.6),
        yticks=range(6),
        yticklabels=[names[k] + "  (" + sys[k]["cells"] + ")" for k in ordered],
        xlabel="Excess variance (pp²)",
    )
    ax.axvline(0, c=gray, lw=1)
    ax.axhline(4.5, color=line)
    ax.get_yticklabels()[-1].set_weight("bold")
    done(
        f,
        "02_excess",
        "A  Three repeats per observed cell. Dashes mark excluded or absent cells. Shading saturates at −130 and +950 pp². Numbers give rounded estimates.\nB  Each draw independently permutes task columns within cells. C  Parentheses count cells. The pooled estimate weights systems equally.",
    )

    p = [x for x in read("tables/policies.csv") if x["metric"] == "nominal"]
    p = sorted(p, key=lambda x: (x["tier"] != "medium", x["policy"]))
    pr = [x for x in read("tables/intake_pairs.csv") if x["frame"] == "primary"]
    put("figures/source/f3_policies.csv", p)
    put("figures/source/f3_intake.csv", pr)
    put("figures/source/f3_shortfall.csv", [sys[k] | dict(arm=k) for k in ordered])
    panels = [
        "primary",
        "heavy_strict",
        "heavy_strict_family",
        "heavy_nominal",
        "heavy_family_nominal",
        "heavy_raw",
        "heavy_family_raw",
    ]
    put("figures/source/f3_stress.csv", [sums[k] for k in panels])
    f = plt.figure(figsize=(13.3, 9.5))
    head(
        f,
        3,
        "Dispersion and delivery shortfalls can move differently",
        "Fewer than half of eligible slots earn full credit   •   Medium is primary   •   Heavy and policy results depend on the memory rule",
    )
    ax = f.add_axes([0.144, 0.563, 0.318, 0.239])
    axis(ax)
    ax.set_title("A    Medium shortfall risk", pad=27)
    for i, k in enumerate(ordered):
        vals = [fn(sys[k], z) * 100 for z in ["ref", "tail"]]
        ax.plot(vals, [i, i], lw=2.2, c="#9DB2C0")
        ax.scatter(
            vals[0],
            i,
            s=73,
            facecolor="white",
            edgecolor=red,
            linewidth=1.7,
            zorder=3,
            label="Matched" if i == 0 else "",
        )
        ax.scatter(
            vals[1], i, s=34, marker="D", color=teal, zorder=4, label="Observed" if i == 0 else ""
        )
        ax.text(
            36.7,
            i,
            f"{vals[1] - vals[0]:+.1f}",
            color=navy,
            va="center",
            size=9.4,
            weight="bold" if i == 5 else "normal",
        )
    ax.set(
        yticks=range(6),
        yticklabels=[names[k] for k in ordered],
        xlim=(-1.5, 43),
        ylim=(5.6, -0.6),
        xlabel="Share missing target (%)",
        xticks=[0, 10, 20, 30],
    )
    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.02, 0.994),
        ncol=2,
        fontsize=9,
        handletextpad=0.3,
        borderaxespad=0,
    )
    ax.text(0.912, 1.035, "Gap (pp)", transform=ax.transAxes, color=gray, size=9, ha="center")
    ax.axhline(4.5, color=line)
    ax.get_yticklabels()[-1].set_weight("bold")
    ax = f.add_axes([0.67, 0.563, 0.28, 0.239])
    axis(ax)
    ax.set_title("B    Heavy stress test", pad=27)
    labels = [
        "Medium · strict",
        "Heavy · strict",
        "Family · strict",
        "All · nominal",
        "Family · nominal",
        "All · raw",
        "Family · raw",
    ]
    for i, k in enumerate(panels):
        a = fn(sums[k], "ratio")
        ax.barh(i, a, height=0.53, color=teal if i == 0 else blue if i < 5 else gray)
        ax.text(a + 0.08, i, f"{a:.2f}×", va="center", size=9.3)
    ax.axvline(1.5, ls="--", c=red, lw=1.5)
    ax.text(1.53, -0.86, "1.5× tolerance", color=red, fontsize=9)
    ax.set(
        xlim=(0, 5.45),
        ylim=(6.6, -0.6),
        yticks=range(7),
        yticklabels=[labels[i] + "  (" + sums[k]["cells"] + ")" for i, k in enumerate(panels)],
        xlabel="Observed / independent variance",
    )
    ax = f.add_axes([0.054, 0.147, 0.475, 0.268])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.3, 8.1)
    f.text(0.053, 0.447, "C    GLM-5.3 changes relative to native", weight="bold", size=12)
    for a, label in zip(
        [0.01, 0.185, 0.50, 0.65, 0.819, 0.986],
        ["Tier", "Policy", "Mean (pp)", "Δ (pp²)", "Miss (pp)", "Gap (pp)"],
    ):
        ax.text(a, 7.65, label, weight="bold", size=9, ha="left" if a < 0.5 else "right")
    for i, x in enumerate(p):
        y = 6.8 - i - (0.34 if i >= 3 else 0)
        if i in [0, 3]:
            ax.text(
                0.01, y, x["tier"].capitalize(), va="center", size=9.7, weight="bold", color=gray
            )
        ax.text(
            0.185,
            y,
            {"fixed-k2": "Fixed 2", "serial": "Serial", "guidance": "Guidance", "burst": "Burst"}[
                x["policy"]
            ],
            va="center",
            size=10,
        )
        for a, key, scale in zip(
            [0.50, 0.65, 0.819, 0.986],
            ["mean_change", "delta_change", "tail_change", "tail_gap_change"],
            [100, 1e4, 100, 100],
        ):
            v = fn(x, key) * scale
            ax.text(a, y, f"{v:+.1f}", ha="right", va="center", size=10)
    for y in (7.35, 4.11, -0.13):
        ax.axhline(y, c=line)
    ax = f.add_axes([0.62, 0.153, 0.33, 0.257])
    axis(ax, "both")
    ax.set_title("D    Intake and full credit within cells", pad=12)
    pts = collections.Counter(
        (round(fn(x, "claim_fraction") * 100, 5), round(fn(x, "dy") * 100, 5)) for x in pr
    )
    ax.axvline(0, c="#94a9ad", lw=0.9)
    ax.axhline(0, c="#94a9ad", lw=0.9)
    for (x, y), m in pts.items():
        ax.scatter(x, y, s=23 * m, c=teal, alpha=0.63, edgecolor="white", lw=0.5)
    ax.set(
        xlabel="Change in claim coverage (pp)",
        ylabel="Change in full credit (pp)",
        xlim=(-105, 105),
        ylim=(-95, 95),
        yticks=[-80, -40, 0, 40, 80],
    )
    ax.text(
        0.035, 0.93, "102 linked repeat pairs", transform=ax.transAxes, fontsize=9.3, color=gray
    )
    done(
        f,
        "03_operations",
        "A  Gap is observed minus matched shortfall. B  Counts are cells. Family retains one slot per repeated family. Nominal uses five seconds per sample.\nC  Exploratory paired changes under nominal timing. Miss is the observed rate. Ten medium workloads, five heavy (three for guidance).\nD  Each difference is later minus earlier. Area represents the number of overlapping points. Claim coverage uses all released tasks by the execution cutoff.",
    )

    floors = [r for r in read("tables/delivery_floors.csv") if r["arm"] == "all"]
    refs = [r for r in read("tables/intake_references.csv") if r["panel"] == "primary"]
    put("figures/source/f4_thresholds.csv", floors)
    put("figures/source/f4_references.csv", refs)
    f = plt.figure(figsize=(13.3, 9.3))
    head(
        f,
        4,
        "The shortfall gap changes sign on the same sessions",
        "Exploratory checks after review   •   34 medium cells, 102 sessions   •   Only the 50% delivery floor was specified in advance",
    )
    ax = f.add_axes([0.105, 0.42, 0.382, 0.35])
    axis(ax, "y")
    ax.set_title("A    Gap at each delivery floor", pad=18)
    x = np.array([0] + [100 * fn(r, "upper_floor") for r in floors])
    y = np.array([100 * fn(r, "gap") for r in floors])
    ax.axhline(0, color=gray, lw=1)
    ax.stairs(y, x, color=navy, lw=1.6, baseline=None)
    for a, b, h in zip(x, x[1:], y):
        ax.fill_between([a, b], [0.0, 0.0], [h, h], color=teal if h > 0 else red, alpha=0.13, lw=0)
    for floor, col, dx, dy in [(50, teal, -21, 1.15), (60, red, 5, 1.2)]:
        u = y[np.flatnonzero(np.isclose(x[1:], floor))[0]]
        ax.scatter(floor, u, color=col, s=52, zorder=5)
        ax.annotate(
            f"{floor}%   {u:+.2f} pp",
            xy=(floor, u),
            xytext=(floor + dx, u + dy),
            color=col,
            weight="bold",
            size=10,
        )
    ax.set(
        xlabel="Minimum share earning full credit (%)",
        ylabel="Observed minus matched shortfall (pp)",
        xlim=(0, 100),
        ylim=(-7.8, 7.8),
        xticks=[0, 20, 40, 50, 60, 80, 100],
        yticks=[-6, -3, 0, 3, 6],
    )
    ax = f.add_axes([0.662, 0.42, 0.273, 0.35])
    axis(ax)
    ax.set_title("B    Expected sample variance", pad=18)
    vals = [fn(r, "expected_variance") * 1e4 for r in refs] + [fn(refs[0], "V_obs") * 1e4]
    for i, h in enumerate(vals):
        ax.barh(i, h, color=[teal, blue, blue, blue, navy][i], height=0.52)
        ax.text(h + 4, i, f"{h:.1f}", va="center", size=9.7)
    ax.set(
        yticks=range(5),
        yticklabels=["Margins only", "Job and day", "Claim status", "Done status", "Observed"],
        xlim=(0, 292),
        ylim=(4.56, -0.56),
        xticks=[0, 50, 100, 150, 200, 250],
        xlabel="Variance of full-credit fraction (pp²)",
    )
    ax.get_yticklabels()[-1].set_weight("bold")
    f.add_artist(Line2D([0.052, 0.954], [0.31, 0.31], transform=f.transFigure, color=line, lw=1))
    f.text(0.055, 0.257, "At a 60% floor", weight="bold", size=13, color=red)
    f.text(0.055, 0.21, "31.50% observed   /   33.81% matched", size=12, weight="bold")
    f.text(
        0.055,
        0.164,
        "The gap was negative for all five systems. The 50% floor\nproduced the largest positive gap among these thresholds.",
        size=10.5,
        linespacing=1.5,
        va="top",
    )
    f.text(0.54, 0.257, "When claim status stays fixed", weight="bold", size=13, color=teal)
    f.text(0.54, 0.21, "1.37× variance   /   +3.19 pp at the 50% floor", size=12, weight="bold")
    f.text(
        0.54,
        0.164,
        "The extra restriction preserves much of the observed spread.\nClaiming a task is itself part of the session outcome.",
        size=10.5,
        linespacing=1.5,
        va="top",
    )
    done(
        f,
        "04_boundaries",
        "A  A miss means strictly below the floor. Each step includes its right endpoint. Positive gaps mean the fitted reference understates misses.\nB  Each reference preserves every task count. The three additional restrictions are separate. Claim and done status use the execution cutoff.\nThese diagnostics reuse recorded outcomes. They cannot estimate causal mediation or forecast a future delivery rate.",
    )
