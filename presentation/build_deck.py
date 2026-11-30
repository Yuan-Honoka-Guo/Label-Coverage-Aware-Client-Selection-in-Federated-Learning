"""Build the CS260D talk as reveal.js HTML and editable PowerPoint."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from html import escape
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt


OUTPUT = Path(__file__).resolve().parent
RESULTS = OUTPUT.parent / "baseline_experiment_fedemd" / "core_analysis"
WIDTH, HEIGHT = 1280, 720
TITLE = "Label-Coverage-Aware Client Selection in Federated Learning"
FONT = "Arial"
PAPER, WHITE = "#F8FAF9", "#FFFFFF"
INK, MUTED, LINE = "#173344", "#4A6472", "#D5E1E2"
DARK, DEEP, LIGHT = "#102B39", "#193C49", "#CBDDE1"
TEAL, MINT, BRIGHT = "#086E61", "#DDF2EA", "#96E1C9"
RUST, PEACH = "#904525", "#F8E9DC"
SOFT = "#EBF2F3"

METHODS = {
    "random": "Random",
    "class_balance_oracle": "Class-balance oracle",
    "coverage_greedy": "Coverage Greedy",
    "rbcs_f": "RBCS-F",
    "size_prop": "Size-prop",
    "fed_cbs": "Fed-CBS",
    "rpow_d": "rpow-d",
    "fed_emd": "FedEMD",
    "fed_budget": "FedBudget",
    "ours": "Ours (W = 10)",
}
DATASETS = {"cifar10": "CIFAR-10", "fashion_mnist": "FashionMNIST"}
SPLITS = ("rare_h20", "rare_h05", "rare_h02", "rare_c1_h10", "rare_c1_h05")
BUDGETS = ("3", "5")
AVAILABILITY = ("always", "rare_low")
CORE_COLUMNS = ("cifar10_mean_pct", "cifar10_rare_pct", "fmnist_mean_pct",
                "fmnist_rare_pct", "presence_pct", "max_gap_rounds")
MATCHED_COLUMNS = ("mean_acc_pct", "rare_acc_pct", "presence_pct", "max_gap_rounds")
FED_CBS = "https://proceedings.mlr.press/v202/zhang23y.html"
SCARCITY = "https://proceedings.mlr.press/v300/zeng26b.html"


def read_csv(filename):
    with (RESULTS / filename).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def load_results():
    table = {r["method"]: {col: float(r[col]) for col in CORE_COLUMNS}
             for r in read_csv("table1.csv")}
    matched_rows = read_csv("matched_configurations.csv")
    matched = {
        (r["method"], r["dataset"], r["split"], r["K"], r["availability"]):
        {col: float(r[col]) for col in MATCHED_COLUMNS}
        for r in matched_rows
    }
    expected = set(product(METHODS, DATASETS, SPLITS, BUDGETS, AVAILABILITY))
    if set(table) != set(METHODS) or set(matched) != expected or len(matched_rows) != len(expected):
        raise ValueError("Incomplete or duplicate full-grid statistics")

    averaged = (("cifar10", "mean_acc_pct"), ("cifar10", "rare_acc_pct"),
                ("fashion_mnist", "mean_acc_pct"), ("fashion_mnist", "rare_acc_pct"),
                (None, "presence_pct"), (None, "max_gap_rounds"))
    for method, values in table.items():
        for col, (dataset, source) in zip(CORE_COLUMNS, averaged):
            value = mean(row[source] for key, row in matched.items()
                         if key[0] == method and (dataset is None or key[1] == dataset))
            if not isclose(value, values[col], abs_tol=1e-12):
                raise ValueError(f"Aggregate mismatch for {method}, {col}")
    return table, matched


@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int
    fill: str
    border: str = ""


@dataclass
class Label:
    value: str
    x: int
    y: int
    w: int
    h: int
    size: int
    color: str = INK
    bold: bool = False
    align: str = "left"
    role: str = ""
    href: str = ""
    reveal: bool = False


@dataclass
class Table:
    x: int
    y: int
    widths: tuple
    header: tuple
    rows: list
    row_height: int = 34
    header_height: int = 46
    size: int = 19
    highlight: int | None = None
    best: set = field(default_factory=set)
    emphasize: set = field(default_factory=set)


@dataclass
class Slide:
    id: str
    duration: int
    notes: str
    dark: bool = False
    items: list = field(default_factory=list)

    def box(self, x, y, w, h, fill, border=""):
        self.items.append(Box(x, y, w, h, fill, border))

    def label(self, value, x, y, w, h, size, color=INK, *,
              bold=False, align="left", role="", href="", reveal=False):
        self.items.append(Label(value, x, y, w, h, size, color, bold, align, role, href, reveal))

    def header(self, category, title):
        self.label(category, 68, 42, 1144, 23, 17, BRIGHT if self.dark else TEAL,
                   bold=True, role="kicker")
        self.label(title, 68, 77, 1144, 68, 48, WHITE if self.dark else INK,
                   bold=True, role="h2")

    def footer(self, source):
        self.box(68, 652, 1144, 1, DEEP if self.dark else LINE)
        self.label(source, 68, 665, 1144, 32, 15, LIGHT if self.dark else MUTED, role="src")


def chip(slide, label, x, y, color, background, width=49, *, height=42):
    slide.box(x, y, width, height, background)
    slide.label(label, x, y, width, height, 20, color, bold=True, align="center")


def show_rounds(slide, sequence, x, y, *, cell=69, active=TEAL, light=MINT, empty=SOFT, empty_ink=MUTED):
    for i, on in enumerate(sequence):
        dx = x + i * cell
        slide.box(dx, y, cell - 7, 40, light if on else empty)
        slide.label("R" if on else "–", dx, y, cell - 7, 40, 23,
                    active if on else empty_ink, bold=on, align="center")


def opening():
    slide = Slide("problem", 30, """Every training round, the server can only ask a few clients to send updates. In this sketch, the common label appears every round. The rare label appears in round one, then goes missing for four rounds. The data is still on the clients that hold it. Our project asks whether remembering these gaps can help the server choose better. The sketch is an illustration.""", dark=True)
    slide.label("CS260D  /  RESEARCH PROJECT", 72, 72, 620, 25, 17, BRIGHT, bold=True, role="kicker")
    slide.label("Can a label disappear\nfrom training?", 72, 146, 630, 197, 60, WHITE, bold=True, role="h1")
    slide.label("Label-coverage-aware client selection\nin federated learning", 75, 390, 598, 90, 31, LIGHT)
    slide.box(721, 137, 491, 371, DEEP)
    slide.label("LABELS IN SELECTED CLIENTS", 752, 160, 420, 29, 17, BRIGHT, bold=True)
    for i in range(5):
        x = 855 + i * 62
        slide.label(str(i + 1), x, 215, 48, 28, 16, LIGHT, align="center")
        chip(slide, "A", x, 254, DARK, LIGHT, 48)
        chip(slide, "R" if i == 0 else "–", x, 312, DARK if i == 0 else LIGHT,
             BRIGHT if i == 0 else DARK, 48)
    slide.label("Round", 752, 215, 99, 28, 17, LIGHT)
    slide.label("Common", 752, 254, 99, 42, 18, WHITE, bold=True)
    slide.label("Rare", 752, 312, 99, 42, 18, WHITE, bold=True)
    slide.box(922, 375, 222, 2, BRIGHT)
    slide.label("4 consecutive missed rounds", 888, 390, 291, 32, 18, BRIGHT, bold=True, align="center")
    slide.label("Illustrative sequence", 752, 456, 395, 28, 16, LIGHT)
    slide.footer("CS260D Project Team")
    return slide


def motivation():
    slide = Slide("concentration", 60, """Rare has a specific meaning in our setup. It describes how many clients hold a label. In this example, both labels have twelve images. A is spread across six clients, while R is concentrated on just two. If those two are offline, or if a small selection misses them, this round has no R examples. Missing that label is therefore much easier even with identical global counts. In the controlled splits we vary label concentration. We also use an availability condition in which the rare-label holders are less likely to be online. This combines a data problem with a scheduling problem.""")
    slide.header("1  /  Define the problem", "Equal sample counts can still produce gaps")
    for y, name, values, ink, tint in (
        (183, "Common label A", [2, 2, 2, 2, 2, 2], INK, SOFT),
        (338, "Rare label R", [0, 6, 0, 0, 6, 0], TEAL, MINT),
    ):
        slide.box(68, y, 1144, 135, WHITE, LINE)
        slide.label(name, 92, y + 23, 277, 39, 28, ink, bold=True)
        slide.label(f"12 images · {sum(v > 0 for v in values)} holders", 92, y + 69, 277, 29, 19, MUTED)
        for i, count in enumerate(values):
            x = 402 + i * 127
            slide.label(f"Client {i + 1}", x, y + 23, 103, 28, 17, MUTED, align="center")
            chip(slide, str(count), x, y + 60, ink if count else MUTED, tint if count else PAPER,
                 103, height=47)
    slide.box(68, 508, 1144, 101, MINT)
    slide.label("If both R holders are offline, R cannot enter training that round.", 92, 526, 1096, 39, 27, TEAL, bold=True)
    slide.label("A small selection budget can also miss R when a holder is online.", 92, 565, 1096, 28, 20, INK)
    slide.footer("Illustrative counts  ·  Project source · HANDOFF, experimental design and availability traces")
    return slide


def related_work():
    slide = Slide("priorities", 55, """Fed-CBS asks how to reduce class imbalance in the combined selected data. Related work also distinguishes class skew from label missingness. Our immediate control, Coverage Greedy, counts the different labels added in the current round. See the two histories. Both cover two labels in every round, but R disappears for four rounds in the upper row and comes back repeatedly in the lower row. The per-round label count cannot distinguish those histories. That difference motivates our question: with the same number of clients per round, can selection that uses the recent history improve coverage and learning?""")
    slide.header("1  /  Define the problem", "What does a single round miss?")
    slide.box(68, 166, 1144, 297, WHITE, LINE)
    slide.label("Two labels per round in both histories", 93, 182, 682, 37, 26, INK, bold=True)
    for i in range(5):
        x = 474 + i * 142
        slide.label(f"Round {i + 1}", x, 225, 112, 26, 17, MUTED, align="center")
    for y, label, sequence in (
        (272, "R absent for four rounds", (True, False, False, False, False)),
        (340, "R returns every other round", (True, False, True, False, True)),
    ):
        slide.label(label, 93, y, 358, 42, 24, INK, bold=True)
        for i, present in enumerate(sequence):
            x = 474 + i * 142
            chip(slide, "A", x, y, INK, SOFT)
            chip(slide, "R" if present else "B", x + 57, y,
                 TEAL if present else INK, MINT if present else SOFT)
    slide.label("A and B are common labels. R is the rare label.", 93, 410, 1092, 29, 18, MUTED)
    slide.box(68, 492, 1144, 113, DARK)
    slide.label("Research question", 91, 507, 1079, 27, 18, BRIGHT, bold=True)
    slide.label("With the same client budget, can selection use label history\nto improve rare-label coverage and learning?", 91, 536, 1079, 59, 25, WHITE, bold=True)
    slide.footer("Illustrative histories  ·  Related work  ·  Zhang et al., ICML 2023  ·  Zeng et al., AISTATS 2026")
    return slide


def hypotheses():
    slide = Slide("hypotheses", 50, """Our method keeps a count of consecutive misses for each label, and it gives a higher score to a candidate who can add a long-missing label. When a rare holder comes online, the extra weight makes that opportunity more likely to be used. Relative to Coverage Greedy, we expect two effects under the same participation budget. First, the longest rare-label gap should get shorter. Second, the model should classify rare labels more accurately. The first is a direct prediction about the schedule. The second is a separate prediction about learning, which we measure on held-out test data.""")
    slide.header("2  /  Method and hypothesis", "Give long-missing labels more weight")
    slide.box(68, 164, 1144, 104, MINT)
    slide.label("A rare holder comes online", 91, 180, 438, 33, 25, TEAL, bold=True)
    slide.label("Use the label’s absence history to decide whether to select it.", 91, 219, 1086, 33, 23, INK)
    for x, tag, title, body in (
        (68, "H1 · COVERAGE", "Shorter gaps", "Reduce the longest time a rare\nlabel stays out of training."),
        (652, "H2 · LEARNING", "Higher rare accuracy", "Improve test accuracy on the\ndesignated rare classes."),
    ):
        slide.box(x, 311, 560, 236, WHITE, LINE)
        slide.box(x, 311, 560, 4, TEAL)
        slide.label(tag, x + 24, 335, 512, 28, 17, TEAL, bold=True)
        slide.label(title, x + 24, 378, 512, 54, 41, INK, bold=True)
        slide.label(body, x + 24, 451, 512, 66, 25, MUTED)
    slide.label("Both predictions are relative to Coverage Greedy under the same client budget.",
                68, 578, 1144, 37, 22, INK, bold=True)
    slide.footer("Project source · REPRODUCE, selector definitions")
    return slide


def worked_example():
    slide = Slide("selection-example", 70, """Return to the first example. We are about to fill a remaining slot in round six. A is already covered by a client selected earlier in this round. Both candidates are online and known. The first adds B, which appeared in the previous round. The second adds R, which was last seen in round one. Coverage Greedy gives both candidates one point, because each adds one new label. [click] Our score assigns B one point and R five, so we select the second candidate. In general we add one to the count of consecutive misses and cap this weight at W, which is ten in our experiments. We count each label once per round when scoring known clients. When R appears in the selected set, its miss counter resets to zero for the next round.""")
    slide.header("2  /  Method and hypothesis", "Walk through one selection")
    slide.label("Round 6  ·  Filling one remaining slot  ·  A is already covered", 68, 150, 1144, 35, 22, MUTED)
    for x, name, selected, label, gap, weight in (
        (68, "Client 1", "A + B", "B", "Seen last round", 1),
        (652, "Client 2", "A + R", "R", "Missing for 4 rounds", 5),
    ):
        chosen = weight > 1
        slide.box(x, 214, 560, 260, WHITE, LINE)
        slide.label(name, x + 22, 230, 503, 36, 27, INK, bold=True)
        slide.label(f"Known labels  ·  {selected}", x + 22, 273, 503, 31, 21, MUTED)
        chip(slide, label, x + 22, 313, TEAL if chosen else INK, MINT if chosen else SOFT, 51, height=41)
        slide.label(gap, x + 92, 316, 412, 34, 22, INK)
        slide.box(x + 22, 370, 516, 1, LINE)
        slide.label("Coverage Greedy", x + 22, 388, 233, 28, 17, MUTED)
        slide.label("1", x + 22, 416, 233, 44, 35, INK, bold=True)
        slide.label("Ours", x + 279, 388, 234, 28, 17, TEAL, bold=True, reveal=True)
        slide.label(str(weight), x + 279, 416, 234, 44, 35, TEAL, bold=True, reveal=True)
    slide.label("Weight = 1 + consecutive missed rounds, capped at W = 10.", 68, 506, 1144, 38, 25, INK, bold=True)
    slide.label("When R returns, its missed-round count resets to zero.", 68, 554, 1144, 35, 23, MUTED)
    slide.footer("Illustrative candidates  ·  Project source · flsim/selectors.py")
    return slide


def information_flow():
    slide = Slide("round-flow", 60, """Each round starts with the online clients. The selector only has a label histogram for a client that has participated before. During warm-up we prioritize unknown clients. After warm-up we explore one unknown client when available, then use the weighted coverage rule for the remaining slots. The exploration slot contributes no predicted coverage in that round. After local training the server receives actual histograms and updates each label’s absence count. These operations are the same for Coverage Greedy. Setting W to one gives every label weight one and recovers that control. This is why we compare to it when we ask what history contributes. Some other baselines, including the class-balance oracle, have upfront access to all client histograms.""")
    slide.header("2  /  Method and hypothesis", "What the server knows and when")
    steps = (
        ("Online clients", "Restrict the candidate set\nto clients online this round."),
        ("Select up to K", "Explore an unknown client.\nScore known clients by\nnew weighted coverage."),
        ("Train and observe", "Receive label histograms\nfrom participants. Update\nmissed-round counts."),
    )
    for n, (title, body) in enumerate(steps):
        x = 68 + n * 396
        slide.box(x, 190, 352, 217, MINT if n == 1 else WHITE, TEAL if n == 1 else LINE)
        slide.label(title, x + 19, 212, 314, 46, 29, INK, bold=True)
        slide.label(body, x + 19, 279, 314, 108, 22, INK)
        if n < len(steps) - 1:
            slide.label("→", x + 352, 256, 44, 48, 30, TEAL, bold=True, align="center")
    slide.box(68, 442, 1144, 150, SOFT)
    slide.label("Same exploration rule as Coverage Greedy", 92, 455, 1096, 36, 26, INK, bold=True)
    slide.label("Warm-up prioritizes unknown clients. After warm-up, reserve one slot if an unknown client is online.",
                92, 498, 1096, 32, 21, INK)
    slide.label("W = 1 gives all labels equal weight and recovers Coverage Greedy.", 92, 539, 1096, 32, 21, TEAL, bold=True)
    slide.footer("Project source · REPRODUCE and flsim/selectors.py")
    return slide


def experiments():
    slide = Slide("experiments", 55, """We ran the full core grid. It crosses two image datasets, five partitions with varied label concentration, two participation budgets and two availability conditions. That gives forty settings for each of ten methods, and we run three seeds per setting and method. Each run uses one hundred clients and five hundred rounds. Local steps and aggregation are matched across methods. For H1 we measure the longest continuous absence for each designated rare label, and average across those labels. For H2 we use test accuracy on those labels averaged over the final ten evaluations. The full grid also includes balanced-holder control partitions.""")
    slide.header("3  /  Conduct experiments", "How we test the hypotheses")
    factor_boxes = (
        ("2 datasets", "CIFAR-10 and\nFashionMNIST"),
        ("5 partitions", "Client label breadth\nand concentration"),
        ("2 budgets", "3 or 5 clients\nper round"),
        ("2 online settings", "Always online or lower\nrare-holder availability"),
    )
    for i, (title, body) in enumerate(factor_boxes):
        x = 68 + 292 * i
        slide.box(x, 163, 268, 144, WHITE, LINE)
        slide.label(title, x + 12, 175, 244, 38, 24, INK, bold=True, align="center")
        slide.label(body, x + 8, 223, 252, 57, 19, MUTED, align="center")
        if i < 3:
            slide.label("×", x + 268, 209, 24, 37, 21, TEAL, bold=True, align="center")
    slide.box(68, 322, 1144, 75, DARK)
    slide.label("40 settings × 10 methods × 3 seeds = 1,200 training runs", 90, 330, 1100, 56, 32,
                WHITE, bold=True, align="center")
    for x, tag, label, body in (
        (68, "H1", "Rare Max Gap ↓", "Longest consecutive absence\nfor a rare label."),
        (652, "H2", "Rare Accuracy ↑", "Mean test accuracy on rare labels\nover the final 10 evaluations."),
    ):
        slide.box(x, 423, 560, 150, MINT)
        chip(slide, tag, x + 20, 443, WHITE, TEAL, 60)
        slide.label(label, x + 96, 440, 444, 43, 26, INK, bold=True)
        slide.label(body, x + 96, 490, 445, 57, 21, INK)
    slide.label("Shared protocol  ·  100 clients · 500 rounds · 10 local SGD steps · equal-weight FedAvg",
                68, 594, 1144, 30, 18, MUTED)
    slide.footer("Project sources · REPRODUCE and core_analysis/summary_table_all.md")
    return slide


def strongest(table, column):
    choose = min if column == "max_gap_rounds" else max
    return choose((m for m in METHODS if m != "ours"), key=lambda m: table[m][column])


def full_results(table):
    counts = ("CIFAR-10 rare", "FashionMNIST rare", "Max gap")
    primary = ("cifar10_rare_pct", "fmnist_rare_pct", "max_gap_rounds")
    improvements = tuple(abs(table["ours"][col] - table[strongest(table, col)][col])
                         for col in primary)
    gap = table["ours"]["max_gap_rounds"]
    rival = strongest(table, "max_gap_rounds")
    slide = Slide("results", 60, f"""This is the full grid and every baseline is here. Start on the right with the coverage hypothesis. The average longest rare-label gap is {gap:.2f} rounds for our method, compared with {table[rival]["max_gap_rounds"]:.2f} for the strongest baseline, {METHODS[rival]}. Then look across the two rare accuracy columns. Our gains over the strongest baseline are {improvements[0]:.2f} percentage points on CIFAR-10 and {improvements[1]:.2f} points on FashionMNIST. The strongest baseline varies by metric. The highlighted Coverage Greedy row is the direct control. The values are descriptive means. The overall CIFAR-10 advantage over the oracle is small, about 0.22 points.""")
    slide.header("4  /  Analyze the results", "Shorter gaps and higher rare-class accuracy")
    rows = [(name, *(f"{table[method][col]:.2f}" for col in CORE_COLUMNS))
            for method, name in METHODS.items()]
    best = {(list(METHODS).index(strongest(table, col)), j)
            for j, col in enumerate(CORE_COLUMNS, 1)}
    slide.items.append(Table(68, 155, (226, 147, 147, 162, 162, 133, 167),
                             ("Method", "CIFAR-10\nMean (%)", "CIFAR-10\nRare (%)",
                              "FashionMNIST\nMean (%)", "FashionMNIST\nRare (%)",
                              "Presence\n(%)", "Max gap\n(rounds)"), rows,
                             row_height=29, header_height=48, size=18,
                             highlight=len(rows)-1, best=best, emphasize={2}))
    for i, (label, delta, unit, sign) in enumerate(zip(counts, improvements, (" pp", " pp", " rounds"), ("+", "+", "−"))):
        x = 68 + i * 388
        slide.box(x, 522, 368, 63, MINT)
        slide.label(label, x + 12, 528, 168, 49, 17, TEAL, bold=True)
        slide.label(f"{sign}{delta:.2f}{unit}", x + 173, 528, 180, 49, 24, TEAL, bold=True, align="right")
    slide.label("Callouts compare with the best baseline per metric. Underlined values mark the best baselines.",
                68, 591, 1144, 27, 17, MUTED)
    slide.footer("Source · core_analysis/table1.csv  ·  20 settings per dataset  ·  Coverage pooled over 40  ·  3 seeds per setting and method")
    return slide


def discussion(matched):
    control = ("coverage_greedy", "cifar10", "rare_h02", "5", "always")
    previous, current = matched[control], matched[("ours", *control[1:])]
    configurations = tuple(product(DATASETS, SPLITS, BUDGETS, AVAILABILITY))
    outcomes = []
    for metric, direction in (("max_gap_rounds", -1), ("rare_acc_pct", 1)):
        pairs = [(matched[("ours", *key)][metric], matched[("coverage_greedy", *key)][metric])
                 for key in configurations]
        wins = sum(direction * (a-b) > 1e-12 for a, b in pairs)
        ties = sum(isclose(a,b,rel_tol=0,abs_tol=1e-12) for a, b in pairs)
        outcomes.append((wins, ties, len(pairs) - wins - ties))
    h1, h2 = outcomes
    slide = Slide("analysis", 55, f"""Now compare specifically with Coverage Greedy, which shares the same exploration policy. The maximum gap is shorter in {h1[0]} settings and tied in {h1[1]}. Rare test accuracy is higher in {h2[0]} settings and lower in {h2[2]}. For example, in the CIFAR-10 two-holder split, with K equal to five and all clients online, the gap shrinks a little while rare accuracy drops by about one point. Both predictions are supported overall by these descriptive comparisons. Each setting has three seeds. We still need to separate the timing of exposure from how many rare examples SGD actually sees.""")
    slide.header("4  /  Analyze the results", "Both predictions are supported overall")
    for x, tag, metric, note, result in (
        (68, "H1 · COVERAGE", "Shorter max gap", f"{h1[1]} tied · {h1[2]} longer", h1),
        (652, "H2 · LEARNING", "Higher rare accuracy", f"{h2[2]} lower · {h2[1]} tied", h2),
    ):
        slide.box(x, 168, 560, 161, MINT)
        slide.label(tag, x + 18, 181, 519, 28, 17, TEAL, bold=True)
        slide.label(f"{result[0]}/40", x + 18, 210, 211, 87, 63, TEAL, bold=True)
        slide.label(metric, x + 237, 220, 303, 35, 25, INK, bold=True)
        slide.label(note, x + 237, 265, 303, 30, 18, MUTED)
    slide.label("Each setting compares Ours with Coverage Greedy.", 68, 339, 1144, 31, 19, MUTED)
    slide.box(68, 390, 1144, 156, PEACH)
    slide.label("Counterexample to expecting both metrics to move together", 92, 403, 1096, 34, 23, RUST, bold=True)
    slide.label("CIFAR-10  ·  two rare-label holders per class  ·  K = 5  ·  always online", 92, 443, 1081, 27, 18, INK)
    slide.label(f"Max gap  ·  {previous['max_gap_rounds']:.1f} → {current['max_gap_rounds']:.1f} rounds",
                92, 481, 515, 41, 25, INK, bold=True)
    slide.label(f"Rare accuracy  ·  {previous['rare_acc_pct']:.2f}% → {current['rare_acc_pct']:.2f}%",
                656, 481, 520, 41, 25, INK, bold=True)
    slide.label("Timing and cumulative rare-label exposure can change together.", 68, 565, 1144, 37, 22, INK, bold=True)
    slide.footer("Source · core_analysis/matched_configurations.csv  ·  Descriptive comparisons of 3-seed setting means")
    return slide


def next_steps():
    slide = Slide("next-steps", 45, """For the final report, we would add a matched-exposure experiment. Hold the client budget, local steps and total number of rare examples seen by SGD fixed. Under the same online trace, compare feasible schedules with a more even spread of rare-label training and a more clustered spread. The rows are a sketch of those schedules, with four equal-sized rare-label batches each. If the more even schedule still improves rare accuracy, we have stronger evidence for the timing mechanism. If the difference shrinks, we would investigate the contribution of total exposure. The takeaway is that the selector made rare-label coverage more regular across the full core grid.""", dark=True)
    slide.header("5  /  Plan next steps", "Test timing at matched exposure")
    slide.label("Keep the client budget and the total rare examples seen by SGD fixed.", 68, 146, 1144, 39, 26, LIGHT)
    slide.box(68, 204, 1144, 227, DEEP)
    slide.label("10 illustrative rounds", 93, 218, 449, 26, 17, LIGHT, bold=True)
    for i in range(10):
        slide.label(str(i + 1), 453 + i * 70, 218, 63, 26, 17, LIGHT, align="center")
    for y, caption, sequence in (
        (269, "Evenly spaced", (True, False, False, True, False, False, True, False, False, True)),
        (330, "Clustered", (False, False, False, True, True, True, True, False, False, False)),
    ):
        slide.label(caption, 93, y, 341, 40, 24, WHITE, bold=True)
        show_rounds(slide, sequence, 453, y, cell=70, active=DARK, light=BRIGHT, empty=DARK, empty_ink=LIGHT)
    slide.label("R = one equal-sized rare-label batch", 93, 384, 1080, 28, 17, LIGHT)
    for x, title, body in (
        (68, "If the advantage persists", "Stronger evidence that timing matters."),
        (652, "If the difference shrinks", "Test how much cumulative exposure explains."),
    ):
        slide.label(title, x, 467, 557, 36, 24, BRIGHT, bold=True)
        slide.label(body, x, 510, 557, 39, 21, WHITE)
    slide.label("Tracking missing labels makes rare-label coverage more regular.", 68, 584, 1144, 37, 22, WHITE, bold=True)
    slide.footer("Proposed experiment for the final report  ·  Illustration shows four rare-label batches per schedule")
    return slide


def appendix_information():
    slide = Slide("appendix-formula", 0, """The gap counter is maintained from actual post-selection observations. With W equal to one, the weights are all one and the exploration and tie rules are the same as Coverage Greedy. An unknown client contributes no forecasted coverage in the round it is explored. The full-histogram baselines have a different information budget. RBCS-F uses participation history. FedBudget uses validation feedback. These are project adaptations under the shared training protocol.""")
    slide.header("Q&A  /  Method", "Scoring and information available")
    slide.box(68, 165, 1144, 129, MINT)
    slide.label("Weight  ·  w(c) = 1 + min(d(c), W − 1)", 92, 175, 1096, 44, 29, TEAL, bold=True)
    slide.label("Client gain  ·  Sum w(c) over known labels c that this candidate adds to the round.",
                92, 228, 1096, 38, 23, INK)
    slide.items.append(Table(68, 321, (454, 690), ("Methods", "Available information"), [
        ("Ours, Coverage Greedy", "Label histograms after participation"),
        ("Class-balance oracle, Fed-CBS, FedEMD", "All client histograms before selection"),
        ("Random, RBCS-F", "Availability, plus participation history for RBCS-F"),
        ("Size-prop, rpow-d", "Client size, plus historical local loss for rpow-d"),
        ("FedBudget", "Held-out validation feedback and past utility"),
    ], row_height=45, size=20))
    slide.footer("Project sources · flsim/selectors.py and calibrated results, comparability and data provenance")
    return slide


def appendix_dataset(dataset, matched):
    label = DATASETS[dataset]
    slide = Slide(f"appendix-{dataset.replace('_','-')}", 0, f"""These are the aligned, full-grid results for {label}. We compare Ours with Coverage Greedy because that control isolates the use of the missing-label weights within the selection algorithm. Each row averages settings that share the named factor. Rows for different factors overlap. The nine baselines are all in the main table, and the matched CSV contains the exact setting-level values. For stronger claims about variation, collect more seeds or pre-register a statistical analysis.""")
    slide.header("Q&A  /  Full-grid breakdown", f"{label} results by experimental factor")
    dimensions = (
        (1, "Partition", ((s, s.removeprefix("rare_")) for s in SPLITS)),
        (2, "Budget", ((k, f"K = {k}") for k in BUDGETS)),
        (3, "Availability", (("always", "Always online"), ("rare_low", "Rare-low"))),
    )
    table_rows = []
    for index, factor, levels in dimensions:
        for value, name in levels:
            cells = []
            selected = [k for k in product((dataset,), SPLITS, BUDGETS, AVAILABILITY)
                        if k[index] == value]
            for metric in ("rare_acc_pct", "max_gap_rounds"):
                for method in ("coverage_greedy", "ours"):
                    cells.append(f"{mean(matched[(method,*k)][metric] for k in selected):.2f}")
            table_rows.append((f"{factor} · {name}", *cells))
    slide.items.append(Table(68, 162, (328, 204, 204, 204, 204),
                             ("Factor and setting", "Rare accuracy (%)\nCoverage Greedy",
                              "Rare accuracy (%)\nOurs", "Max gap (rounds)\nCoverage Greedy",
                              "Max gap (rounds)\nOurs"), table_rows, row_height=40, header_height=52, size=19))
    slide.label("Each row averages matching settings for this dataset. Factor groups overlap.", 68, 595, 1144, 33, 19, MUTED)
    slide.footer("Source · core_analysis/matched_configurations.csv  ·  3 seeds per original setting and method")
    return slide


def appendix_calibration():
    slide = Slide("appendix-calibration", 0, """The calibrated FedEMD setting came from selection-only simulations. We keep the calibrated beta fixed in the final main results. We match the model and main training protocol across two runner backends. Histograms, validation feedback and other inputs also differ across baselines. Our verification covers the full grid of submitted configuration summaries. Independent checks at the level of the full raw logs would be a separate validation step.""")
    slide.header("Q&A  /  Fair comparisons", "FedEMD calibration and comparability")
    for x, title, body in (
        (68, "FedEMD calibration", "7 candidates across 840\nselection-only simulations.\n\nβ = 0.0001 was locked\nbefore the formal comparison."),
        (652, "Shared protocol", "Same model, rounds, local SGD\nsteps, and equal client weights.\n\nRunner backends and baseline\ninformation access differ."),
    ):
        slide.box(x, 178, 560, 304, WHITE, LINE)
        slide.label(title, x + 23, 201, 514, 46, 30, TEAL, bold=True)
        slide.label(body, x + 23, 265, 514, 189, 25, INK)
    slide.box(68, 510, 1144, 80, MINT)
    slide.label("Full-grid evidence  ·  400 complete method–setting summaries, 3 seeds per group.",
                91, 523, 1093, 53, 22, TEAL, bold=True)
    slide.footer("Project sources · calibration/beta_lock.json, REPRODUCE, and core_analysis/summary_table_all.md")
    return slide


def appendix_questions():
    slide = Slide("appendix-questions", 0, """If asked why look at the longest gap, explain that it captures a long absence that average presence can miss. If asked whether to use this selector on real devices, highlight that label histogram sharing, representative availability, and the cost of preferring rare holders need checking. For mechanism questions, return to the matched-exposure experiment. The papers listed here motivate group class balance and the distinction between skew and missingness. They do not supply our experimental evidence.""")
    slide.header("Q&A  /  References", "Discussion questions and sources")
    slide.box(68, 169, 1144, 195, WHITE, LINE)
    for i, question in enumerate((
        "Would average presence tell a different story from the longest gap?",
        "How would selection change if clients shared coarser label information?",
        "How can we hold rare-label exposure fixed under real availability constraints?",
    )):
        slide.label(question, 94, 186 + i * 50, 1092, 42, 25, INK, bold=True)
    slide.label("Related work", 68, 395, 1144, 38, 25, TEAL, bold=True)
    slide.label("Zhang et al. · Fed-CBS: Client sampling via class-imbalance reduction · ICML 2023",
                68, 442, 1144, 34, 21, INK, href=FED_CBS)
    slide.label("Zeng et al. · Disentangling federated learning heterogeneity · AISTATS 2026",
                68, 485, 1144, 34, 21, INK, href=SCARCITY)
    slide.label("Project evidence  ·  Method code, reproduction guide, full-grid Table I, matched configurations.",
                68, 538, 1144, 34, 20, MUTED)
    slide.footer("Sources linked in the deck and presentation README")
    return slide


def build_slides():
    table, matched = load_results()
    slides = [
        opening(), motivation(), related_work(), hypotheses(), worked_example(),
        information_flow(), experiments(), full_results(table), discussion(matched), next_steps(),
        appendix_information(), *(appendix_dataset(d, matched) for d in DATASETS),
        appendix_calibration(), appendix_questions(),
    ]
    if sum(s.duration for s in slides) != 9 * 60:
        raise ValueError("Main talk must total 9 minutes")
    return slides


def box_style(x, y, w, h):
    return f"left:{x}px;top:{y}px;width:{w}px;height:{h}px"


def html_box(item):
    attrs = f'fill="{item.fill}"'
    if item.border:
        attrs += f' stroke="{item.border}"'
    return f'<rect x="{item.x}" y="{item.y}" width="{item.w}" height="{item.h}" {attrs}/>'


def html_label(item):
    style = (f"{box_style(item.x,item.y,item.w,item.h)};font-size:{item.size}px;"
             f"color:{item.color};font-weight:{700 if item.bold else 400};text-align:{item.align}")
    tag = item.role if item.role in {"h1", "h2"} else "p"
    extra_class = " fragment" if item.reveal else ""
    fragment_index = ' data-fragment-index="0"' if item.reveal else ""
    content = escape(item.value).replace("\n", "<br>")
    if item.href:
        content = f'<a href="{escape(item.href,quote=True)}">{content}</a>'
    return (f'<{tag} class="placed-text {item.role}{extra_class}"{fragment_index} style="{style}">'
            f'<span>{content}</span></{tag}>')


def table_format(table, row, col):
    if row < 0:
        return DARK, WHITE, True, False
    if row == table.highlight:
        return MINT, TEAL, True, False
    background = ("#E8EFF6" if row in table.emphasize else
                  (WHITE if row % 2 == 0 else SOFT))
    best = (row, col) in table.best
    return background, TEAL if best else INK, best or col == 0, best


def table_alignment(table, col):
    value = table.rows[0][col]
    return "right" if col > 0 and all(c.isdigit() or c in ".−" for c in value) else "left"


def html_table(table):
    geometry = box_style(table.x, table.y, sum(table.widths),
                         table.header_height + table.row_height * len(table.rows))
    lines = [f'<table class="placed-table" style="{geometry};font-size:{table.size}px">',
             "<colgroup>" + "".join(f'<col style="width:{w}px">' for w in table.widths) + "</colgroup>"]
    for row, cells in enumerate((table.header, *table.rows), -1):
        if row in (-1, 0):
            lines.append("<thead>" if row == -1 else "<tbody>")
        height = table.header_height if row < 0 else table.row_height
        lines.append(f'<tr style="height:{height}px">')
        for col, value in enumerate(cells):
            tag = "th" if row < 0 or col == 0 else "td"
            attrs = ' scope="col"' if row < 0 else (' scope="row"' if col == 0 else '')
            background, foreground, bold, underline = table_format(table, row, col)
            style = (f"background:{background};color:{foreground};font-weight:{700 if bold else 400};"
                     f"text-align:{table_alignment(table, col)};"
                     f"text-decoration:{'underline' if underline else 'none'}")
            content = escape(value).replace("\n", "<br>")
            lines.append(f'<{tag}{attrs} style="{style}">{content}</{tag}>')
        lines.append("</tr>")
        if row == -1:
            lines.append("</thead>")
    lines.append("</tbody></table>")
    return "\n".join(lines)


def notes_text(slide, *, static=False):
    timing = f"[~{slide.duration} s]" if slide.duration else "[Q&A]"
    text = slide.notes.replace("[click]", "[pause]") if static else slide.notes
    return f"{timing}\n\n{text}"


def write_html(slides):
    sections = []
    for slide in slides:
        background = DARK if slide.dark else PAPER
        svg = "".join(html_box(item) for item in slide.items if isinstance(item, Box))
        labels = "\n".join(html_label(item) for item in slide.items if isinstance(item, Label))
        tables = "\n".join(html_table(item) for item in slide.items if isinstance(item, Table))
        speaker_notes = escape(notes_text(slide)).replace("\n\n", "</p><p>")
        timing = f' data-timing="{slide.duration}"' if slide.duration else ""
        sections.append(
            f'<section id="{slide.id}" data-background-color="{background}"{timing}>\n'
            f'<div class="slide-scene" style="background:{background}">\n'
            f'<svg class="scene-diagram" viewBox="0 0 {WIDTH} {HEIGHT}" aria-hidden="true">{svg}</svg>\n'
            f'{labels}\n{tables}\n</div>\n<aside class="notes"><p>{speaker_notes}</p></aside>\n</section>'
        )

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{TITLE}</title>
  <link rel="stylesheet" href="vendor/reveal/reset.css">
  <link rel="stylesheet" href="vendor/reveal/reveal.css">
  <link rel="stylesheet" href="css/custom.css">
</head>
<body>
<div class="reveal"><div class="slides">
{chr(10).join(sections)}
</div></div>
<script src="vendor/reveal/reveal.js"></script>
<script src="vendor/reveal/plugin/notes.js"></script>
<script>
  Reveal.initialize({{
    hash: true,
    width: {WIDTH},
    height: {HEIGHT},
    margin: 0,
    center: false,
    controls: false,
    progress: false,
    transition: 'fade',
    transitionSpeed: 'fast',
    pdfSeparateFragments: false,
    pdfMaxPagesPerSlide: 1,
    plugins: [RevealNotes]
  }});
</script>
</body>
</html>
"""
    (OUTPUT / "slides" / "index.html").write_text(html, encoding="utf-8")


def px(pixels):
    return Inches(pixels / 96)


def rgb(value):
    return RGBColor.from_string(value.removeprefix("#"))


def write_text(frame, value, size, color, bold, align, *, href="", underline=False):
    frame.clear()
    frame.word_wrap = True
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.margin_top = frame.margin_bottom = 0
    for n, line in enumerate(value.split("\n")):
        p = frame.paragraphs[0] if n == 0 else frame.add_paragraph()
        p.alignment = PP_ALIGN.RIGHT if align == "right" else PP_ALIGN.CENTER if align == "center" else PP_ALIGN.LEFT
        p.space_before = p.space_after = Pt(0)
        p.line_spacing = Pt(size * 0.75 * 1.12)
        run = p.add_run()
        run.text = line
        if href:
            run.hyperlink.address = href
        run.font.name = FONT
        run.font.size = Pt(size * 0.75)
        run.font.bold = bold
        run.font.underline = underline or bool(href)
        run.font.color.rgb = rgb(color)


def pptx_box(slide, item):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                                  px(item.x), px(item.y), px(item.w), px(item.h))
    style = shape.element.find(qn("p:style"))
    if style is not None:
        shape.element.remove(style)
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(item.fill)
    if item.border:
        shape.line.color.rgb = rgb(item.border)
        shape.line.width = Pt(0.75)
    else:
        shape.line.fill.background()


def pptx_label(slide, item):
    shape = slide.shapes.add_textbox(px(item.x), px(item.y), px(item.w), px(item.h))
    frame = shape.text_frame
    frame.margin_left = frame.margin_right = 0
    write_text(frame, item.value, item.size, item.color, item.bold, item.align, href=item.href)


def pptx_table(slide, table):
    graphic = slide.shapes.add_table(len(table.rows) + 1, len(table.widths), px(table.x), px(table.y),
                                     px(sum(table.widths)), px(table.header_height + table.row_height * len(table.rows)))
    native = graphic.table
    native.first_row = native.first_col = native.horz_banding = native.vert_banding = False
    for j, width in enumerate(table.widths):
        native.columns[j].width = px(width)
    for i, cells in enumerate((table.header, *table.rows)):
        row = i - 1
        native.rows[i].height = px(table.header_height if row < 0 else table.row_height)
        for j, value in enumerate(cells):
            cell = native.cell(i, j)
            background, foreground, bold, underline = table_format(table, row, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(background)
            cell.margin_left = cell.margin_right = px(11)
            cell.margin_top = cell.margin_bottom = 0
            write_text(cell.text_frame, value, table.size, foreground, bold,
                       table_alignment(table, j), underline=underline)


def write_pptx(slides):
    deck = Presentation()
    deck.slide_width, deck.slide_height = px(WIDTH), px(HEIGHT)
    deck.core_properties.title = TITLE
    deck.core_properties.subject = "CS260D research project presentation"
    deck.core_properties.author = "CS260D Project Team"
    for slide in slides:
        new = deck.slides.add_slide(deck.slide_layouts[6])
        new.background.fill.solid()
        new.background.fill.fore_color.rgb = rgb(DARK if slide.dark else PAPER)
        for item in slide.items:
            if isinstance(item, Box):
                pptx_box(new, item)
            elif isinstance(item, Label):
                pptx_label(new, item)
            else:
                pptx_table(new, item)
        new.notes_slide.notes_text_frame.text = notes_text(slide, static=True)
    deck.save(OUTPUT / "label-coverage-presentation.pptx")


if __name__ == "__main__":
    slides = build_slides()
    write_html(slides)
    write_pptx(slides)
