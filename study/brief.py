from io import BytesIO
from pathlib import Path

import matplotlib as mpl
from pypdf import PdfReader, PdfWriter
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from .files import readjs


def build():
    face = Path(mpl.get_data_path()) / "fonts/ttf"
    for tag, file in [("Book", "DejaVuSans"), ("Bold", "DejaVuSans-Bold")]:
        pdfmetrics.registerFont(TTFont(tag, str(face / (file + ".ttf"))))
    W, H = 960, 664
    data = BytesIO()
    c = Canvas(data, pagesize=(W, H), invariant=True)
    navy = "#142E44"
    teal = "#007D78"
    gray = "#506477"

    def txt(x, y, s, size=12, font="Book", color=navy):
        c.setFillColor(HexColor(color))
        c.setFont(font, size)
        c.drawString(x, H - y, s)
        assert x + pdfmetrics.stringWidth(s, font, size) < W - 20, s

    def rule(y):
        c.setStrokeColor(HexColor("#D6E0E5"))
        c.line(48, H - y, W - 48, H - y)

    def para(x, y, w, s, size=12, leading=18):
        for line in simpleSplit(s, "Book", size, w):
            txt(x, y, line, size)
            y += leading
        return y

    def top(label):
        txt(48, 41, label, 11, "Bold", teal)
        txt(743, 41, "26 DECEMBER 2026", 10, "Bold", gray)
        rule(57)

    p = readjs("tables/primary.json")["estimate"]
    top("AOS-BENCH    /    SECONDARY ANALYSIS")
    txt(48, 106, "When tasks fail together in one agent session", 30, "Bold")
    para(
        48,
        142,
        852,
        "Task success rates understated the variation across repeats of the same system and workload. Scores reflect final verifier credit. The archive lacks a snapshot at the deadline.",
        15.5,
        23,
    )
    rule(198)
    for x, num, label in [
        (48, f"{p['ratio']:.2f}×", "within-condition variance ratio"),
        (386, f"+{100 * p['tail_gap']:.2f} pp", "shortfall gap at the 50% floor"),
        (697, str(p["trials"]), "comparable sessions"),
    ]:
        txt(x, 248, num, 29, "Bold", teal)
        txt(x, 272, label, 12, "Book", gray)
    rule(298)
    txt(48, 339, "What the comparison holds fixed", 16, "Bold")
    txt(509, 339, "How far the evidence extends", 16, "Bold")
    para(
        48,
        371,
        394,
        "Within each system and workload, we kept every task’s observed number of successes and randomized which of the three repeats received them. The variance of the full-credit fraction was 0.02377, against 0.01019 under independence.",
        12.3,
        18.5,
    )
    para(
        48,
        491,
        394,
        "Fewer than half the eligible tasks earned full credit in 20.00% of sessions after weighting, compared with 14.54% in the fitted count distribution. These are in-sample results for a hypothetical threshold.",
        12.3,
        18.5,
    )
    para(
        509,
        371,
        398,
        "One workload contributed 66% of the excess. Omitting it lowered the ratio to 1.58. A workload bootstrap gave a descriptive range of 1.23–3.49, which crosses the 1.5 operating tolerance.",
        12.3,
        18.5,
    )
    para(
        509,
        477,
        398,
        "The shortfall gap shrank to +0.62 points after omitting two curl variants. It reversed at a 60% floor on the original tasks. These exploratory checks support retaining whole sessions and testing the actual target.",
        12.3,
        18.5,
    )
    rule(609)
    txt(
        48,
        635,
        "Five fixed systems    /    34 system–workload cells    /    891 verified task outcomes    /    29 task variants",
        10.5,
        "Bold",
        gray,
    )
    c.showPage()
    top("READING THE EVIDENCE    /    METHODS AND LIMITS")
    txt(48, 103, "How to interpret the comparison", 24, "Bold")
    parts = [
        (
            "01   What counts as delivery",
            "The verifier must award exactly 1. We use 102 of 146 retained native medium sessions and weight systems equally, then workloads equally within each system. The 2.33 ratio pools within-condition variances. Including differences in mean success across conditions gives a separate 1.24 ratio for the mixture of single sessions.",
        ),
        (
            "02   What the shuffle tests",
            "Excess variance was +0.013575 fraction². No draw among 10,000 reached it under independent column shuffles within and across cells. The upper Monte Carlo value is 1/10,001. In a stress test synchronizing extreme shuffles across cells, the upper tail reaches 5.76%. Shared tasks and execution times make this assumption consequential.",
        ),
        (
            "03   Why the delivery floor has its own analysis",
            "Variance does not determine the probability below a particular threshold. The strict shortfall gap had a workload-resampling range of +0.75 to +11.85 percentage points. In the expanded heavy stress test, the gap was negative under nominal timing despite excess variance. Its sign changed on the strict heavy subset.",
        ),
        (
            "04   What still needs evidence",
            "The published medium mean rewards reproduce to one decimal place. Heavy results are sensitive to incomplete timing and repair provenance. New disjoint workload families, more repetitions and timestamped memory and verification snapshots would support a stronger service-risk assessment.",
        ),
    ]
    for j, (h, s) in enumerate(parts):
        y = 148 + 108 * j
        txt(48, y, h, 14, "Bold", teal)
        assert para(48, y + 24, 852, s, 11.6, 16.7) <= y + 99
    rule(569)
    txt(
        48,
        594,
        "Source runs by Zhu et al.  ·  AOS-Bench, arXiv:2610.33178v2  ·  Trajectories v2 at cc35ed6f5e63",
        10.7,
        "Bold",
        navy,
    )
    txt(
        48,
        617,
        "AI-assisted retrospective analysis. No benchmark reruns. Full data lineage, claims and code accompany this brief.",
        10.4,
        "Book",
        gray,
    )
    for x, label, url in [
        (48, "Paper", "https://arxiv.org/abs/2610.33178v2"),
        (
            130,
            "Release",
            "https://huggingface.co/datasets/AOS-Bench/AOS-Bench-Trajectories-v2/tree/cc35ed6f5e637c165568e5ecdffae2c8458f047d",
        ),
        (226, "Framework", "https://github.com/AOS-Bench/AOS-Bench"),
    ]:
        txt(x, 641, label, 10.4, "Bold", teal)
        c.linkURL(url, (x, H - 646, x + 78, H - 626), relative=0, thickness=0)
    c.showPage()
    c.save()
    first = PdfReader(data)
    writer = PdfWriter()
    writer.add_page(first.pages[0])
    for fig in ["01_completion", "02_excess", "03_operations", "04_boundaries"]:
        page = PdfReader("figures/" + fig + ".pdf").pages[0]
        writer.add_page(page)
    writer.add_page(first.pages[1])
    writer.add_metadata(
        {"/Title": "When tasks fail together in one agent session | AOS-Bench secondary analysis"}
    )
    for i, title in enumerate(
        [
            "Measured result",
            "Completion distributions",
            "Excess variance",
            "Operational comparisons",
            "Floor and intake checks",
            "Methods and limits",
        ]
    ):
        writer.add_outline_item(title, i)
    writer.write("Research_brief.pdf")
    assert len(PdfReader("Research_brief.pdf").pages) == 6
