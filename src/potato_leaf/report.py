"""Draw the two figures of the README from results/evaluation.json."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import RESULTS

BLUE, ORANGE = "#257de0", "#f47230"
INK, QUIET, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CONDITIONS = {
    "color": "New leaves, original photograph",
    "rotated": "New leaves, turned by 90 degrees",
    "darker": "New leaves, 40% darker",
    "blurred": "New leaves, blurred",
    "swapped_test": "New leaves, new background",
    "field": "Web photographs (PlantDoc)",
}
STYLE = {
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": QUIET,
    "xtick.color": QUIET,
    "ytick.color": INK,
    "axes.edgecolor": AXIS,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "axes.grid.axis": "x",
    "grid.color": GRID,
    "axes.axisbelow": True,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "savefig.dpi": 200,
}


def accuracy_figure(results):
    figure, ax = plt.subplots(figsize=(8.2, 4.1), layout="constrained")
    series = {
        "Trained on all four versions of each photograph": ("network, all versions", BLUE, -0.15),
        "Trained on the original photographs only": ("network, color only", ORANGE, 0.15),
    }
    for legend, (model, color, shift) in series.items():
        values = [
            (results["field"] if c == "field" else results["models"])[model]["accuracy" if c == "field" else c]
            for c in CONDITIONS
        ]
        values = [v.get("accuracy", v) for v in values]
        for row, v in enumerate(values):
            ax.plot(
                [100 * v["low"], 100 * v["high"]],
                [row + shift] * 2,
                color=color,
                lw=2,
                solid_capstyle="round",
            )
        ax.scatter(
            [100 * v["value"] for v in values],
            [i + shift for i in range(len(values))],
            s=75,
            color=color,
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
            label=legend,
        )
    ax.set_yticks(range(len(CONDITIONS)), CONDITIONS.values())
    ax.invert_yaxis()
    ax.set_xlim(40, 101)
    ax.set_xlabel("Photographs classified correctly (%), with 95% intervals")
    figure.legend(loc="outside upper left", frameon=False, ncols=1, handletextpad=0.4)
    figure.savefig(RESULTS / "accuracy.png")
    plt.close(figure)


def monitor_figure(results):
    names = {
        "color": "No change",
        "darker": "All 40% darker",
        "rotated": "All turned by 90 degrees",
        "blurred_quarter": "A quarter blurred",
        "blurred": "All blurred",
        "swapped_test": "All on new backgrounds",
        "field_quarter": "A quarter from the web",
        "field": "All from the web",
    }
    monitor = results["monitor"]
    values = [100 * monitor["alarms"][n] for n in names]
    figure, ax = plt.subplots(figsize=(8.2, 3.6), layout="constrained")
    ax.barh(range(len(names)), values, height=0.55, color=BLUE)
    for row, value in enumerate(values):
        ax.annotate(f"{value:.1f}%", (value, row), (5, 0), textcoords="offset points", va="center", color=INK)
    ax.set_yticks(range(len(names)), names.values())
    ax.invert_yaxis()
    ax.set_xlim(0, 109)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel(f"Windows of {monitor['window']} photographs that raise an alarm (%)")
    figure.savefig(RESULTS / "monitor.png")
    plt.close(figure)


def main():
    results = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf-8"))
    with plt.rc_context(STYLE):
        accuracy_figure(results)
        monitor_figure(results)


if __name__ == "__main__":
    main()
