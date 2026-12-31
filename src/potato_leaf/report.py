"""Draw the figures of the README and the technical report from the measured results."""

import json

import matplotlib.pyplot as plt

from .config import RESULTS

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
CLASS_COLORS = {"early_blight": BLUE, "late_blight": ORANGE, "healthy": AQUA}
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


def classifiers_figure(results):
    """Every kind of classifier on the network and on the descriptors, on three kinds of photographs."""
    rows = {
        "MobileNet, linear layer (served)": "network, all versions",
        "MobileNet, SVM": "network, svm",
        "MobileNet, MLP": "network, mlp",
        "MobileNet, random forest": "network, forest",
        "Descriptors, SVM": "descriptors",
        "Descriptors, MLP": "descriptors, mlp",
        "Descriptors, random forest": "descriptors, forest",
    }
    figure, ax = plt.subplots(figsize=(8.2, 4.3), layout="constrained")
    series = {"New leaves": ("color", BLUE), "New leaves, new background": ("swapped_test", ORANGE)}
    series["Web photographs (PlantDoc), MobileNet only"] = ("field", AQUA)
    for legend, (condition, color) in series.items():
        if condition == "field":
            values = [results["field"].get(name, {}).get("accuracy") for name in rows.values()]
        else:
            values = [results["models"][name][condition]["accuracy"] for name in rows.values()]
        for row, v in enumerate(values):
            if v:
                ax.plot([100 * v["low"], 100 * v["high"]], [row, row], color=color, lw=2, solid_capstyle="round")
        known = [(100 * v["value"], row) for row, v in enumerate(values) if v]
        ax.scatter(
            *zip(*known, strict=True), s=75, color=color, edgecolor="white", linewidth=1.5, zorder=3, label=legend
        )
    ax.set_yticks(range(len(rows)), rows)
    ax.invert_yaxis()
    ax.set_xlim(40, 101)
    ax.set_xlabel("Photographs classified correctly (%), with 95% intervals")
    figure.legend(loc="outside upper left", frameon=False, ncols=1, handletextpad=0.4)
    figure.savefig(RESULTS / "classifiers.png")
    plt.close(figure)


def monitor_figure(results):
    names = {
        "field": "All from the web",
        "swapped_test": "All on new backgrounds",
        "blurred": "All blurred",
        "field, 25%": "A quarter from the web",
        "swapped_test, 25%": "A quarter on new backgrounds",
        "blurred, 25%": "A quarter blurred",
        "field, 10%": "A tenth from the web",
        "rotated": "All turned by 90 degrees",
    }
    changes = results["monitor"]["changes"]
    figure, ax = plt.subplots(figsize=(8.2, 3.6), layout="constrained")
    for row, name in enumerate(names):
        median, p90 = changes[name]["median"], changes[name]["p90"]
        if median is None:
            ax.annotate("no alarm within 1,000", (1000, row), va="center", ha="right", color=QUIET)
            continue
        ax.plot([median, p90 or 1000], [row, row], color=BLUE, lw=2, solid_capstyle="round")
        ax.scatter(median, row, s=75, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"{median:.0f}", (median, row), (-8, 0), textcoords="offset points", va="center", ha="right")
    ax.set_yticks(range(len(names)), names.values())
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_xscale("log")
    ax.set_xlim(1.5, 1000)
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200, 500, 1000], ["2", "5", "10", "20", "50", "100", "200", "500", "1000"])
    ax.minorticks_off()
    ax.set_xlabel("Photographs until the alarm (median, and line to the 90th percentile)")
    figure.savefig(RESULTS / "monitor.png")
    plt.close(figure)


def release_figure(results):
    simulation = results["simulation"]
    panels = (
        ("loss_of_healthy_recall", "released_despite_loss", "Better on average, but loses healthy leaves"),
        ("gain_of_mean_accuracy", "released_after_gain", "Better on average, and loses nothing"),
    )
    axes_titles = ("Recall of healthy leaves lost (points)", "Mean accuracy gained (points)")
    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), layout="constrained", sharey=True)
    for ax, (x, y, title), label in zip(axes, panels, axes_titles, strict=True):
        points = [100 * v for v in simulation[x]]
        for key, color, name in ((y, BLUE, "The rules used here"), (f"{y}_plain", ORANGE, "Release if more accurate")):
            ax.plot(points, [100 * v for v in simulation[key]], color=color, lw=2, label=name, solid_capstyle="round")
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel(label)
        ax.set_xlim(0, 1.03 * points[-1])
        ax.set_ylim(-2, 102)
        ax.grid(True, axis="y")
        ax.grid(False, axis="x")
    axes[0].set_ylabel("Released in simulation (%)")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", frameon=False, ncols=2)
    figure.savefig(RESULTS / "release.png")
    plt.close(figure)


def main():
    plt.switch_backend("Agg")  # writes files and needs no screen
    results = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf-8"))
    simulation = json.loads((RESULTS / "release.json").read_text(encoding="utf-8"))
    with plt.rc_context(STYLE):
        accuracy_figure(results)
        classifiers_figure(results)
        monitor_figure(results)
        release_figure(simulation)


if __name__ == "__main__":
    main()
