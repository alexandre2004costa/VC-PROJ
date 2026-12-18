"""Rebuild the pipeline diagram and result charts in docs/media/diagrams.

Chart values come from the project report (docs/report.pdf, Tables I and III).
Run from the repository root: python docs/media/diagrams/src/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "text.color": INK,
                     "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": INK, "font.size": 12})


def bar(ax, y, value, height, color, top):
    """Bar with a rounded data end and a square baseline."""
    radius = min(0.012 * top, value / 2)
    ax.add_patch(FancyBboxPatch((0, y - height / 2), value, height, linewidth=0, facecolor=color,
                                boxstyle=f"round,pad=0,rounding_size={radius}", mutation_aspect=height * 4 / top, snap=False))
    ax.barh(y, 2 * radius, height, color=color, linewidth=0, snap=False)


def finish(ax, top, title, subtitle):
    ax.set_xlim(0, top)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.figure.text(0.03, 0.93, title, fontsize=16, fontweight="bold", va="center")
    ax.figure.text(0.03, 0.855, subtitle, fontsize=11.5, color=MUTED, va="center")


def counting():
    rows = [("Classical detector", 2.63), ("Tiny CNN", 1.87), ("Hybrid CNN", 1.57), ("Deep CNN", 1.44), ("ResNet18", 1.44)]
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=150)
    fig.subplots_adjust(left=0.2, right=0.95, top=0.78, bottom=0.1)
    for i, (_, value) in enumerate(rows):
        bar(ax, -i, value, 0.46, BLUE, 3)
        ax.text(value + 0.04, -i, f"{value:.2f}", va="center", fontweight="bold")
    ax.set_yticks([-i for i in range(len(rows))], [r[0] for r in rows])
    ax.set_xticks([0, 1, 2, 3])
    ax.set_ylim(-len(rows) + 0.5, 0.5)
    finish(ax, 3, "Every CNN counts better than the classical detector",
           "Mean absolute error in balls per image, lower is better (held-out images)")
    fig.savefig(OUT / "counting-results.png")


def retrieval():
    metrics = ["Hit@1", "Hit@5", "Top-5 overlap"]
    series = [("Ball layout", BLUE, [0.5306, 0.7755, 0.4939]), ("Appearance", ORANGE, [0.0816, 0.2041, 0.1306])]
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=150)
    fig.subplots_adjust(left=0.16, right=0.95, top=0.72, bottom=0.1)
    for s, (name, color, values) in enumerate(series):
        for i, value in enumerate(values):
            y = -i + (0.17 if s == 0 else -0.17)
            bar(ax, y, value, 0.30, color, 1)
            ax.text(value + 0.012, y, f"{value:.2f}", va="center", fontweight="bold")
        ax.plot([], [], "s", color=color, markersize=10, label=name)
    ax.set_yticks([0, -1, -2], metrics)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.50", "0.75", "1"])
    ax.set_ylim(-2.55, 0.55)
    finish(ax, 1, "Ball layout finds similar tables far more often than appearance",
           "Agreement with a ranking built from the annotated ball positions, 49 queries, higher is better")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, frameon=False, handletextpad=0.3, borderaxespad=0.1)
    fig.savefig(OUT / "retrieval-results.png")


def pipeline():
    lanes = [
        ("Task 1", "Classical vision", BLUE, ["Classify\ncamera view", "Find table\nedges", "Segment\nnon-felt blobs", "Colour and\nstripe features"], "Numbered\nballs"),
        ("Task 2", "Counting", "#00b894", ["Crop to\nthe felt", "CNN regressor\n(ResNet18)"], "Ball\ncount"),
        ("Task 3.1", "Detection", "#f2a600", ["YOLOv8s\nfinds balls", "ResNet18\nclassifies crops"], "Boxes and\nclasses"),
        ("Task 3.2", "Retrieval", "#6a4ce2", ["YOLOv8s ball\npositions", "Project to top\nview (Task 1)", "Layout\ndescriptor"], "Most similar\ntables"),
    ]
    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=130)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis("off")

    def box(x, y, text, face, edge, color=INK, weight="normal", w=1.62, h=0.86):
        ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.1", facecolor=face, edgecolor=edge, linewidth=1.5))
        ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=11.5, color=color, fontweight=weight, linespacing=1.25)

    arrow = dict(arrowstyle="-|>", color="#8a8a8a", linewidth=1.5, shrinkA=0, shrinkB=0)
    box(0.3, 3.1, "Broadcast\nframe", INK, INK, "white", "bold", h=1.1)
    ax.plot([2.2, 2.2], [0.8, 5.4], color="#8a8a8a", linewidth=1.5)
    ax.plot([1.92, 2.2], [3.1, 3.1], color="#8a8a8a", linewidth=1.5)
    for i, (task, label, color, steps, result) in enumerate(lanes):
        y = 5.4 - i * 4.6 / 3
        ax.text(2.45, y + 0.13, task, fontsize=12.5, fontweight="bold", va="center")
        ax.text(2.45, y - 0.15, label, fontsize=10.5, color=MUTED, va="center")
        ax.plot([2.2, 2.38], [y, y], color="#8a8a8a", linewidth=1.5)
        ax.annotate("", (4.0, y), (3.68, y), arrowprops=arrow)
        for k, step in enumerate(steps):
            x = 4.0 + k * 1.78
            box(x, y, step, "white", color)
            ax.annotate("", (x + 1.78 if k < len(steps) - 1 else 11.08, y), (x + 1.62, y), arrowprops=arrow)
        box(11.08, y, result, "#f3f5f8", color, weight="bold")
    fig.savefig(OUT / "pipeline.png")


if __name__ == "__main__":
    counting()
    retrieval()
    pipeline()
