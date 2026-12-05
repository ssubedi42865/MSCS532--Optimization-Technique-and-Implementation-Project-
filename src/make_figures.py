"""Draw the charts and diagrams from results/results.json and results/c_run.csv."""
# FLOW: load the saved results, then draw and save one figure at a time.
# Nothing is re-measured here.
import csv
import json
from pathlib import Path

import matplotlib
# Draw straight to image files; no window is needed.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Locate the project folder and make sure the figure folder exists.
ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "fig"
FIG.mkdir(exist_ok=True)
# R holds the Python results; C holds the rows from the C program.
R = json.loads((ROOT / "results" / "results.json").read_text())
C = list(csv.DictReader(open(ROOT / "results" / "c_run.csv")))
# Shared colors and style so the charts look consistent.
BLUE, ORANGE, AQUA, VIOLET, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#777777"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 220})


# Helper: tidy the layout, write the file, free the figure.
def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name)
    plt.close(fig)


# FIGURE: how each layout arranges memory (a drawing, not data).
# Layout diagram
fig, ax = plt.subplots(figsize=(7, 3))
cols = {"x": BLUE, "v": ORANGE, "m": AQUA}


# Draw one colored memory cell; the first letter picks the color.
def cell(x, y, t):
    ax.add_patch(Rectangle((x, y), .9, .6, color=cols[t[0]]))
    ax.text(x + .45, y + .3, t, ha="center", va="center", color="white", fontsize=9)


ax.text(0, 3.75, "Array of structures (AoS): fields of one particle sit together", fontsize=10)
# AoS row: loop over particles, then over their fields.
for i in range(3):
    # SoA row: loop over fields, then over particles.
    for j, f in enumerate("xvm"):
        cell(i * 3.1 + j * .92, 2.95, f"{f}{i}")
ax.text(0, 2.25, "Structure of arrays (SoA): values of one field sit together", fontsize=10)
for j, f in enumerate("xvm"):
    for i in range(3):
        cell(j * 3.1 + i * .92, 1.45, f"{f}{i}")
ax.text(0, .8, "Linked list: each node is found only through a pointer", fontsize=10)
# Linked row: boxes in scrambled order, joined by arrows.
for k, i in enumerate((2, 0, 1)):
    ax.add_patch(Rectangle((k * 3.4, 0), 1.6, .55, fill=False))
    ax.text(k * 3.4 + .8, .27, f"particle {i}", ha="center", va="center", fontsize=9)
    if k < 2:
        ax.annotate("", (k * 3.4 + 3.35, .27), (k * 3.4 + 1.65, .27),
                    arrowprops=dict(arrowstyle="->"))
ax.set_xlim(-.1, 9.3)
ax.set_ylim(-.1, 4.1)
ax.axis("off")
save(fig, "layouts.png")

# FIGURE: root-cause counts, typed in from the published study.
# Study taxonomy (counts from Figure 2 of Azad et al., 2023)
cats = ["Algorithm / data structure", "Micro-architectural", "Inefficient parallelization",
        "Memory management", "Missing parallelism", "Other (five groups)"]
vals = [73, 58, 15, 13, 12]
# Whatever is not in the five named groups goes into 'Other'.
vals.append(186 - sum(vals))
fig, ax = plt.subplots(figsize=(7, 2.8))
bars = ax.barh(cats[::-1], vals[::-1], color=BLUE)
ax.bar_label(bars, padding=3)
ax.set_xlabel("Performance bugs (n = 186)")
save(fig, "taxonomy.png")

# FIGURE: Python time per particle, one line for each layout.
names = ["Linked list (shuffled)", "Object list", "NumPy AoS", "NumPy SoA"]
fig, ax = plt.subplots(figsize=(7, 3.5))
for name, color, mk in zip(names, (VIOLET, GREY, ORANGE, BLUE), "osD^"):
    # Pick this layout's rows, then convert seconds to ns per particle.
    pts = [r for r in R["layouts"] if r["layout"] == name]
    ax.loglog([r["n"] for r in pts], [r["seconds"] / r["n"] * 1e9 for r in pts],
              marker=mk, color=color, label=name)
ax.set_xlabel("Number of particles")
ax.set_ylabel("Nanoseconds per particle")
ax.legend(frameon=False, fontsize=8, ncol=2)
save(fig, "python_time.png")

# FIGURE: memory per particle at the largest size.
big = [r for r in R["layouts"] if r["n"] == 1_000_000 and "in-place" not in r["layout"]]
fig, ax = plt.subplots(figsize=(7, 2.4))
bars = ax.barh([r["layout"] for r in big][::-1],
               [r["bytes_per_item"] for r in big][::-1], color=BLUE)
ax.bar_label(bars, fmt="%.0f B", padding=3)
ax.set_xlabel("Bytes per particle (n = 1,000,000)")
ax.set_xlim(0, 450)
save(fig, "memory.png")

fig, ax = plt.subplots(figsize=(7, 3.2))
# FIGURE: the same time-per-particle chart for the C results.
for key, label, color, mk in (("linked", "Linked list", VIOLET, "o"),
                              ("aos", "AoS", ORANGE, "D"), ("soa", "SoA", BLUE, "^")):
    pts = [r for r in C if r["layout"] == key]
    ax.loglog([int(r["n"]) for r in pts],
              [float(r["seconds"]) / int(r["n"]) * 1e9 for r in pts],
              marker=mk, color=color, label=label)
ax.set_xlabel("Number of particles")
ax.set_ylabel("Nanoseconds per particle")
ax.legend(frameon=False)
save(fig, "c_time.png")

fig, ax = plt.subplots(figsize=(7, 3))
# FIGURE: sequential versus random access.
for order, color, mk in (("sequential", BLUE, "o"), ("random", ORANGE, "D")):
    pts = [r for r in R["locality"] if r["order"] == order]
    ax.loglog([r["n"] for r in pts], [r["seconds"] / r["n"] * 1e9 for r in pts],
              marker=mk, color=color, label=order)
ax.set_xlabel("Array length")
ax.set_ylabel("Nanoseconds per element")
ax.legend(frameon=False)
save(fig, "locality.png")
