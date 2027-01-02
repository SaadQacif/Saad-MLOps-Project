"""Draw the figures of the study: python -m potato_leaf.shift.figures.

Every figure is written twice, as an image for the report and as a vector graphic for the article.
"""

import json
from datetime import date

import matplotlib.pyplot as plt
import numpy as np

from ..config import ROOT
from ..report import AQUA, BLUE, INK, ORANGE, QUIET, STYLE
from .models import NETWORKS, Cell
from .summarise import RESULTS

FIGURES = RESULTS / "figures"
VECTOR = ROOT / "paper/figures"
SERIES = dict(zip(NETWORKS, (BLUE, ORANGE, AQUA), strict=True))
TITLES = {"mobilenet": "MobileNetV3", "resnet50": "ResNet-50", "dinov2": "DINOv2 ViT-S/14"}
IMAGES = {
    "original": "Original photographs",
    "photometric": "and photometric changes",
    "background": "and random backgrounds",
    "all": "Served recipe, all versions",
}
MAPS = {
    "none": "No alignment",
    "mean": "Mean",
    "diagonal": "Mean and variance",
    "coral": "CORAL",
    "transport": "Transport",
}
SETS = {"source": "PlantVillage, held-out", "test": "Tanzania 2023, test", "replication": "Tanzania 2025"}
ROLES = {"baseline": "Baseline", "final": "Final method", "chosen on PlantVillage": "Chosen on PlantVillage"}


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def balanced(results, cell, name):
    if name == "source":
        return results["source"][cell.name]["color"]
    return results["matrix"][cell.name][name]["interval"]


def cells_figure(results, rows, cell):
    """Balanced accuracy of three networks for the rows of one factor, on the source and on both targets."""
    figure, axes = plt.subplots(1, 3, figsize=(10.4, 0.62 * len(rows) + 1.5), sharey=True, layout="constrained")
    for ax, (key, title) in zip(axes, SETS.items(), strict=True):
        for k, (network, color) in enumerate(SERIES.items()):
            for row, level in enumerate(rows):
                v, at = balanced(results, cell(network, level), key), row + 0.22 * (k - 1)
                ax.plot([100 * v["low"], 100 * v["high"]], [at, at], color=color, lw=2, solid_capstyle="round")
                legend = TITLES[network] if ax is axes[0] and row == 0 else None
                ax.scatter(100 * v["value"], at, s=60, color=color, edgecolor="white", lw=1.5, zorder=3, label=legend)
        ax.axvline(100 / 3, color=QUIET, lw=1, ls=(0, (3, 3)), zorder=0)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlim(0, 101)
    axes[0].set_yticks(range(len(rows)), rows.values())
    axes[0].invert_yaxis()
    axes[1].set_xlabel("Balanced accuracy (%) with 95% confidence interval. The dashed line marks chance.")
    figure.legend(loc="outside upper left", frameon=False, ncols=3, handletextpad=0.3)
    return figure


def risk_figure(results):
    """Risk-coverage curves of the maximum probability for the compared methods."""
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True, layout="constrained")
    labels = {}
    for role, cell in results["focus"].items():
        labels.setdefault(cell, []).append(ROLES[role])
    for ax, name in zip(axes, ("test", "replication"), strict=True):
        for (cell, roles), color in zip(labels.items(), SERIES.values(), strict=False):
            curve = results["selective"][cell]["scores"]["maximum"][name]["curve"]
            legend = " and ".join(roles) if ax is axes[0] else None
            ax.plot(np.arange(1, 101), 100 * np.array(curve), color=color, lw=2, label=legend)
        ax.axhline(10, color=QUIET, lw=1, ls=(0, (3, 3)), zorder=0)
        ax.set_title(SETS[name], fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Coverage (%)")
        ax.grid(True, axis="both")
        ax.set_xlim(0, 101)
    axes[0].set_ylim(0, None)
    axes[0].set_ylabel("Selective risk (%)", color=QUIET)
    figure.legend(loc="outside upper left", frameon=False, ncols=3, handlelength=1.4)
    return figure


def changes_figure(results):
    """Loss of balanced accuracy under each controlled change, for the served recipe on three networks."""
    found = {n: results["counterfactual"][Cell(n).name] for n in NETWORKS}
    names = [k for k in found["mobilenet"] if k != "unchanged"]
    names.sort(key=lambda k: np.mean([found[n][k]["change"]["difference"] for n in NETWORKS]))
    figure, ax = plt.subplots(figsize=(8.2, 6.6), layout="constrained")
    for k, (network, color) in enumerate(SERIES.items()):
        for row, name in enumerate(names):
            v, at = found[network][name]["change"], row + 0.2 * (k - 1)
            ax.plot([100 * v["low"], 100 * v["high"]], [at, at], color=color, lw=2, solid_capstyle="round")
            legend = TITLES[network] if row == 0 else None
            ax.scatter(100 * v["difference"], at, s=42, color=color, edgecolor="white", lw=1.2, zorder=3, label=legend)
    ax.axvline(0, color=QUIET, lw=1, zorder=0)
    ax.set_yticks(range(len(names)), [n[0].upper() + n[1:] for n in names])
    ax.invert_yaxis()
    ax.set_xlabel("Change of the balanced accuracy on held-out leaves (points), 95% interval")
    figure.legend(loc="outside upper left", frameon=False, ncols=3, handletextpad=0.3)
    return figure


def adaptation_figure(results):
    """How the gain from CORAL depends on the size and on the class proportions of the adaptation set."""
    figure, axes = plt.subplots(1, 2, figsize=(9.8, 3.7), layout="constrained")
    for network, color in SERIES.items():
        rows = results["networks"][network]["sensitivity"]
        matrix = results["matrix"]
        none = matrix[Cell(network).name]["test"]["balanced_accuracy"]
        full = matrix[Cell(network, "all", "coral").name]["test"]["balanced_accuracy"]
        by_size = {}
        for r in rows:
            if r["study"] == "adaptation photographs":
                by_size.setdefault(r["value"], []).append(100 * (r["balanced_accuracy"] - none))
        sizes = [*by_size, 900]
        middle = [*(np.mean(v) for v in by_size.values()), 100 * (full - none)]
        axes[0].plot(sizes, middle, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.2, label=TITLES[network])
        for size, values in by_size.items():
            axes[0].plot([size] * 2, [min(values), max(values)], color=color, lw=1.2, alpha=0.6)
        skewed = [r for r in rows if r["study"].startswith("one class") and r["alignment"] == "coral"]
        for row, label in enumerate(("early_blight", "late_blight", "healthy")):
            values = [100 * (r["balanced_accuracy"] - none) for r in skewed if r["value"] == label]
            at = row + 0.2 * (list(SERIES).index(network) - 1)
            axes[1].plot([min(values), max(values)], [at, at], color=color, lw=2, solid_capstyle="round")
            axes[1].scatter(np.mean(values), at, s=60, color=color, edgecolor="white", lw=1.5, zorder=3)
    for ax in axes:
        ax.grid(True, axis="both")
    axes[0].axhline(0, color=QUIET, lw=1, zorder=0)
    axes[1].axvline(0, color=QUIET, lw=1, zorder=0)
    axes[0].set_xscale("log")
    axes[0].set_xticks([30, 90, 300, 900], ["30", "90", "300", "900"])
    axes[0].minorticks_off()
    axes[0].set_xlabel("Unlabelled photographs, equal class proportions")
    axes[0].set_ylabel("Gain from CORAL (points)", color=QUIET)
    axes[1].set_yticks(range(3), ["80% early blight", "80% late blight", "80% healthy"])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Gain from CORAL (points), 100 photographs")
    figure.legend(loc="outside upper left", frameon=False, ncols=3, handlelength=1.2)
    return figure


def calibration_figure(results):
    """Reliability of the stated probabilities of the baseline and of the final method."""
    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.9), sharex=True, sharey=True, layout="constrained")
    for ax, name in zip(axes, ("test", "replication"), strict=True):
        ax.plot([33, 100], [33, 100], color=QUIET, lw=1, ls=(0, (3, 3)), zorder=0)
        for role, color in (("baseline", BLUE), ("final", ORANGE)):
            bins = np.array(results["reliability"][results["focus"][role]][name])
            legend = ROLES[role] if ax is axes[0] else None
            ax.plot(*(100 * bins.T), color=color, lw=2, marker="o", ms=6, mec="white", mew=1, label=legend)
        ax.set_title(SETS[name], fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Stated probability (%)")
        ax.grid(True, axis="both")
        ax.set_ylim(0, 101)
    axes[0].set_ylabel("Observed accuracy (%)", color=QUIET)
    figure.legend(loc="outside upper left", frameon=False, ncols=2, handlelength=1.2)
    return figure


def parts_figure(results):
    """Every cell on both collections: detection of a disease, and identification of the blight."""
    figure, axes = plt.subplots(1, 2, figsize=(8.6, 4.4), layout="constrained")
    titles = {"detection": "Diseased or healthy", "identification": "Early or late blight"}
    for ax, (part, title) in zip(axes, titles.items(), strict=True):
        ax.plot([20, 100], [20, 100], color=QUIET, lw=1, ls=(0, (3, 3)), zorder=0)
        ax.axhline(50, color=QUIET, lw=1, zorder=0)
        ax.axvline(50, color=QUIET, lw=1, zorder=0)
        for network, color in SERIES.items():
            found = [v for k, v in results["parts"].items() if k.startswith(network)]
            at = [[100 * v[n][part]["value"] for v in found] for n in ("test", "replication")]
            legend = TITLES[network] if ax is axes[0] else None
            ax.scatter(*at, s=52, color=color, edgecolor="white", lw=1.2, zorder=3, label=legend)
        ax.set(xlim=(20, 100), ylim=(20, 100), aspect="equal", xlabel="Tanzania 2023, balanced accuracy (%)")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.grid(True, axis="both")
    axes[0].set_ylabel("Tanzania 2025, balanced accuracy (%)", color=QUIET)
    figure.legend(loc="outside upper left", frameon=False, ncols=3, handletextpad=0.3)
    return figure


def days_figure(results):
    """Recall of each class on each day of the test partition. The size of a mark follows the number of groups."""
    found, known = results["days"]["methods"], results["days"]["groups"]["test"]
    figure, axes = plt.subplots(1, 3, figsize=(10.4, 3.6), sharey=True, width_ratios=(3, 3, 6), layout="constrained")
    for i, (ax, (name, days)) in enumerate(zip(axes, known.items(), strict=True)):
        for k, ((cell, entry), color) in enumerate(zip(found.items(), SERIES.values(), strict=False)):
            y = [100 * entry["by class and day"][str(i)][day]["value"] for day in days]
            x, size = np.arange(len(days)) + 0.2 * (k - 1), 24 + 4 * np.array(list(days.values()))
            role = next(ROLES[r] for r, c in results["focus"].items() if c == cell)
            ax.plot(x, y, color=color, lw=1, alpha=0.5, zorder=2)
            ax.scatter(x, y, s=size, color=color, edgecolor="white", lw=1.2, zorder=3, label=None if i else role)
        ticks = [f"{date.fromisoformat(d):%-d %b}\n{n} groups" for d, n in days.items()]
        ax.set_xticks(range(len(days)), ticks, fontsize=8)
        ax.set_xlim(-0.6, len(days) - 0.4)
        ax.set_title(name.replace("_", " ").capitalize(), fontsize=10, color=INK, loc="left")
        ax.grid(True, axis="y")
    axes[0].set_ylim(-3, 103)
    axes[0].set_ylabel("Recall (%)", color=QUIET)
    legend = figure.legend(loc="outside upper left", frameon=False, ncols=3, handletextpad=0.3)
    for handle in legend.legend_handles:
        handle.set_sizes([60])
    return figure


def images_figure(results):
    return cells_figure(results, IMAGES, Cell)


def alignment_figure(results):
    return cells_figure(results, MAPS, lambda network, method: Cell(network, "all", method))


DRAWN = {
    "training_images": images_figure,
    "alignment": alignment_figure,
    "risk_coverage": risk_figure,
    "controlled_changes": changes_figure,
    "adaptation": adaptation_figure,
    "reliability": calibration_figure,
    "parts": parts_figure,
    "days": days_figure,
}


def main():
    names = ("matrix", "source", "focus", "selective", "counterfactual", "networks", "reliability", "parts", "days")
    results = {name: load(name) for name in names}
    for folder in (FIGURES, VECTOR):
        folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE | {"pdf.fonttype": 42}):
        for name, draw in DRAWN.items():
            figure = draw(results)
            figure.savefig(FIGURES / f"{name}.png")
            figure.set_size_inches(figure.get_size_inches() * (0.86, 0.9))  # larger letters on a printed page
            figure.savefig(VECTOR / f"{name}.pdf", metadata={"CreationDate": None})
            plt.close(figure)


if __name__ == "__main__":
    main()
