"""Compute every number of the report from the stored probabilities: python -m potato_leaf.shift.summarise.

Nothing is trained here. The step needs research/results/parts, the manifest of the field photographs and the manifest
of PlantVillage, all of which are in the repository.
"""

import json
from dataclasses import replace

import numpy as np
import pandas as pd

from .. import CLASSES
from ..config import load_params
from ..data import load_manifest
from . import days, labels, metrics, occlusion, operating
from .audit import PLANTDOC
from .collect import TARGETS, targets
from .experiment import PARTS, one_per_group
from .gate import External, decide
from .models import BASELINE, NETWORKS, Cell, matrix
from .neighbours import PAUSES, TIMES, chains
from .represent import HOME, PROPERTIES, first_photographs
from .selective import (
    area_under_risk,
    certified_threshold,
    confidence,
    coverage_at_risk,
    evidence_of_risk,
    risk_coverage,
    thresholds,
)
from .study import choose, comparisons, difference, hypotheses, right, table

RESULTS = HOME / "results"
MEASURED = HOME / "results"  # where the other steps left the reference values, the bundles' evidence and the costs
SETS = ("selection", "calibration", "test", "replication")
EXPLORATORY = ("plantdoc", "plantdoc, confirmed")


class Stored:
    """The stored probabilities, with the classes and groups of the photographs they belong to."""

    def __init__(self, folder=PARTS):
        self.arrays, self.records = {}, {}
        for network in NETWORKS:
            with np.load(folder / f"{network}.npz") as arrays:
                self.arrays |= {k if k.startswith(network) else f"{network}/{k}": arrays[k] for k in arrays.files}
            self.records[network] = json.loads((folder / f"{network}.json").read_text(encoding="utf-8"))
        manifest, rows = load_manifest(), targets()
        self.labels = np.array([CLASSES.index(c) for c in manifest.label])
        self.leaves = manifest.leaf_id.to_numpy()
        self.first = np.flatnonzero(manifest.index.isin(first_photographs(manifest).index))
        self.targets, self.partition = rows, rows.partition.to_numpy()
        self.classes = np.array([CLASSES.index(c) for c in rows.label])
        self.groups = rows.group.to_numpy()
        self.plantdoc = pd.read_csv(PLANTDOC)

    def rows(self, name):
        if name in EXPLORATORY:
            return np.ones(len(self.plantdoc), bool) if name == "plantdoc" else self.plantdoc.confirmed.to_numpy()
        return self.partition == name

    def set(self, name):
        rows = self.rows(name)
        if name in EXPLORATORY:
            chosen = self.plantdoc[rows]
            return {
                "labels": np.array([CLASSES.index(c) for c in chosen.label]),
                "groups": chosen.group.to_numpy(),
            }
        return {"labels": self.classes[rows], "groups": self.groups[rows]}

    def p(self, cell, name):
        """Probabilities of a cell on one partition, normalised again after storage in single precision."""
        where = "plantdoc" if name in EXPLORATORY else "target"
        p = self.arrays[f"{cell.name}/{where}"][self.rows(name)].astype(np.float64)
        return p / p.sum(axis=1, keepdims=True)

    def held_out(self, cell, version="color"):
        p = self.arrays[f"{cell.name}/source/{version}"].astype(np.float64)
        return p / p.sum(axis=1, keepdims=True)

    def scores(self, cell, name):
        """Every confidence score of a cell on a partition, or on held-out source photographs with name `source`."""
        p = self.held_out(cell) if name == "source" else self.p(cell, name)
        where = "source" if name == "source" else "target"
        rows = slice(None) if name == "source" else self.rows(name)
        familiar = {k: self.arrays[f"{cell.network}/scores/{where}/{k}"][rows] for k in ("neighbours", "mahalanobis")}
        return confidence(p) | familiar


def source_table(stored):
    """Balanced accuracy of every cell on held-out leaves of PlantVillage, with original and replaced backgrounds."""
    found = {}
    for cell in matrix():
        found[cell.name] = {
            v: metrics.interval(right(stored.held_out(cell, v), stored.labels), stored.labels, stored.leaves)
            for v in ("color", "swapped_test")
        }
    return found


def contrasts(found, sets, focus):
    """Paired differences that the protocol treats as descriptive: the final method, and each network by itself."""
    pairs = {"final method against baseline": (focus["final"], focus["baseline"])}
    pairs["final method against the method chosen on PlantVillage"] = focus["final"], focus["chosen on PlantVillage"]
    for n in NETWORKS:
        pairs[f"{n}: random backgrounds against original images"] = Cell(n, "background"), Cell(n, "original")
        pairs[f"{n}: CORAL against no alignment"] = Cell(n, "all", "coral"), Cell(n)
    return {
        title: {
            name: metrics.compare(*(right(found[c][name], sets[name]["labels"]) for c in pair), **sets[name])
            for name in ("test", "replication")
        }
        for title, pair in pairs.items()
    }


def parts(p, labels, groups):
    """The two decisions within the task: diseased or healthy, and which blight if the leaf is diseased."""
    healthy = CLASSES.index("healthy")
    sick = labels != healthy
    blights = [c for c in range(len(CLASSES)) if c != healthy]
    detected = (p.argmax(axis=1) != healthy) == sick
    named = np.array(blights)[p[sick][:, blights].argmax(axis=1)] == labels[sick]
    return {
        "detection": metrics.interval(detected, sick.astype(int), groups),
        "identification": metrics.interval(named, labels[sick], groups[sick]),
    }


def exploratory(stored, sets):
    """The analyses that were added after the first results. The second collection has its own reference."""
    found = {}
    for network in NETWORKS:
        prefix = f"{network}/exploratory/"
        for key in (k.removeprefix(prefix) for k in stored.arrays if k.startswith(prefix)):
            entry, values = {}, stored.arrays[prefix + key].astype(np.float64)
            for name in ("test", "replication"):
                truth = sets[name]
                if len(values) == len(stored.targets):
                    p = values[stored.rows(name)]
                elif name == "replication":
                    p = values
                else:
                    continue
                correct = right(p, truth["labels"])
                entry[name] = parts(p, **truth) | {"accuracy": metrics.interval(correct, **truth)}
                entry[name]["recall"] = [float(correct[truth["labels"] == c].mean()) for c in range(len(CLASSES))]
                if key.startswith("equal shares"):
                    for title, cell in (("no alignment", Cell(network)), ("the baseline", BASELINE)):
                        before = right(stored.p(cell, name), truth["labels"])
                        entry[name][f"against {title}"] = metrics.compare(correct, before, **truth)
            found.setdefault(network, {})[key] = entry
    return found


def selective(stored, cell, settings):
    """Risk and coverage of all scores, and the thresholds certified on the calibration partition."""
    found = {"scores": {}, "certified": []}
    for name in ("test", "replication"):
        truth = stored.set(name)
        correct = right(stored.p(cell, name), truth["labels"])
        for score, values in stored.scores(cell, name).items():
            area, excess = area_under_risk(correct, values)
            coverage, risk = risk_coverage(correct, values)
            half = values >= np.median(values)
            at = np.linspace(0.01, 1, 100)
            found["scores"].setdefault(score, {})[name] = {
                "area": area,
                "excess": excess,
                "coverage_at_risk": {str(r): coverage_at_risk(correct, values, r) for r in settings["risks"]},
                "rejected_by_class_at_half_coverage": [
                    float(1 - half[truth["labels"] == c].mean()) for c in range(len(CLASSES))
                ],
                "curve": np.round(np.interp(at, coverage, risk), 4).tolist(),
            }
    calibration = stored.set("calibration")
    score = stored.scores(cell, "calibration")["maximum"]
    correct = right(stored.p(cell, "calibration"), calibration["labels"])
    grid = thresholds(stored.scores(cell, "selection")["maximum"])
    for risk in settings["risks"]:
        threshold = certified_threshold(correct, score, calibration["groups"], grid, risk, settings["alpha"])
        entry = {"risk": risk, "threshold": threshold}
        for name in ("test", "replication", "source") if threshold is not None else ():
            labels = stored.labels if name == "source" else stored.set(name)["labels"]
            p = stored.held_out(cell) if name == "source" else stored.p(cell, name)
            answered = p.max(axis=1) >= threshold
            entry[name] = {
                "coverage": float(answered.mean()),
                "risk": float((~right(p, labels))[answered].mean()) if answered.any() else None,
                "rejected_by_class": [float(1 - answered[labels == c].mean()) for c in range(len(CLASSES))],
            }
        found["certified"].append(entry)
    return found


def scaled(p, t):
    """Probabilities after temperature scaling."""
    z = np.log(np.maximum(p, 1e-12)) / t
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def conformal(p, labels, new, new_labels, level):
    """Prediction sets that hold every class whose probability reaches a quantile of the calibration photographs."""
    score = np.sort(1 - p[np.arange(len(p)), labels])
    rank = int(np.ceil((len(score) + 1) * level))
    limit = score[rank - 1] if rank <= len(score) else 1.0
    inside = 1 - new <= limit
    covered = inside[np.arange(len(new)), new_labels]
    return {
        "coverage": float(covered.mean()),
        "coverage_by_class": [float(covered[new_labels == c].mean()) for c in range(len(CLASSES))],
        "mean_size": float(inside.sum(axis=1).mean()),
        "single": float((inside.sum(axis=1) == 1).mean()),
    }


def calibration(stored, cell, level, seed=0):
    """Temperature scaling and conformal sets, calibrated on held-out source leaves and on the target."""
    rng = np.random.default_rng(seed)
    source = one_per_group(np.arange(len(stored.labels)), stored.leaves, rng)
    truth = stored.set("calibration")
    target = one_per_group(np.arange(len(truth["labels"])), truth["groups"], rng)
    domains = {
        "source": (stored.held_out(cell)[source], stored.labels[source]),
        "target": (stored.p(cell, "calibration")[target], truth["labels"][target]),
    }
    found = {}
    for name in ("test", "replication"):
        p, labels = stored.p(cell, name), stored.set(name)["labels"]
        entry = {"temperature": {"none": {"value": 1.0}}, "conformal": {}}
        for domain, (q, known) in domains.items():
            entry["temperature"][domain] = {"value": metrics.temperature(np.log(np.maximum(q, 1e-12)), known)}
            entry["conformal"][domain] = conformal(q, known, p, labels, level)
        for values in entry["temperature"].values():
            measured = metrics.report(scaled(p, values["value"]), labels)
            values |= {k: measured[k] for k in ("log_loss", "brier", "calibration_error", "mean_confidence")}
        found[name] = entry
    return found


def reliability(p, labels, bins=10):
    """Mean stated probability and observed accuracy in bins that hold equal numbers of photographs."""
    stated, correct = p.max(axis=1), right(p, labels)
    parts = np.array_split(np.argsort(stated, kind="stable"), bins)
    return [[round(float(stated[b].mean()), 4), round(float(correct[b].mean()), 4)] for b in parts]


def novelty(stored):
    """Share of the photographs that the novelty test rejects at two levels, and the accuracy on the accepted ones."""
    found = {}
    for network in NETWORKS:
        p = stored.arrays[f"{network}/scores/target/novelty_p"]
        values = {name: p[stored.rows(name)] for name in ("test", "replication")}
        values["plantdoc"] = stored.arrays[f"{network}/scores/plantdoc/novelty_p"]
        found[network] = {}
        for name, v in values.items():
            accepted, labels = v > 0.01 + 1e-6, stored.set(name)["labels"]
            correct = right(stored.p(Cell(network), name), labels)
            found[network][name] = {str(a): float((v <= a + 1e-6).mean()) for a in (0.01, 0.05)}
            found[network][name] |= {
                "accepted": int(accepted.sum()),
                "accuracy of the accepted": float(correct[accepted].mean()) if accepted.any() else None,
                "rejected_by_class": [
                    float(1 - accepted[labels == c].mean()) if (labels == c).any() else None
                    for c in range(len(CLASSES))
                ],
            }
    return found


def counterfactual(stored):
    """Accuracy on held-out leaves after each controlled change, and its difference from the unchanged photograph."""
    labels, leaves, found = stored.labels[stored.first], stored.leaves[stored.first], {}
    for cell in (c for c in matrix() if c.alignment == "none" and c.classifier == "linear"):
        prefix = f"{cell.name}/changed/"
        names = [k.removeprefix(prefix) for k in stored.arrays if k.startswith(prefix)]
        before = right(stored.held_out(cell)[stored.first], labels)
        found[cell.name] = {"unchanged": metrics.interval(before, labels, leaves)}
        for name in names:
            after = right(stored.arrays[prefix + name], labels)
            entry = metrics.interval(after, labels, leaves)
            entry["change"] = metrics.compare(after, before, labels, leaves, count=1000)
            entry["recall"] = [float(after[labels == c].mean()) for c in range(len(CLASSES))]
            found[cell.name][name] = entry
    return found


def by_severity(stored, cell):
    """Recall of the diseased leaves by quarter of the visible damage, unchanged and under three controlled changes."""
    labels, severity = stored.labels[stored.first], stored.arrays["mobilenet/severity"]
    prefix, found = f"{cell.name}/changed/", {}
    chosen = {"unchanged": stored.held_out(cell)[stored.first]}
    for name in ("background: foliage", "framing: 60% of the leaf", "scale: 40% on foliage"):
        chosen[name] = stored.arrays[prefix + name]
    for c in range(2):
        rows = np.flatnonzero(labels == c)
        quarters = np.array_split(rows[np.argsort(severity[rows], kind="stable")], 4)
        found[CLASSES[c]] = {k: [float(right(p[q], labels[q]).mean()) for q in quarters] for k, p in chosen.items()}
        found[CLASSES[c]]["damaged share"] = [float(severity[q].mean()) for q in quarters]
    return found


def errors(stored, cell, name):
    """How the error rate of a cell depends on properties of the image, within and across the classes."""
    rows, measured = stored.targets[stored.rows(name)], stored.arrays["mobilenet/properties"][stored.rows(name)]
    labels, wrong = stored.set(name)["labels"], ~right(stored.p(cell, name), stored.set(name)["labels"])
    p, found = stored.p(cell, name), {}
    for key, values in zip(PROPERTIES, measured.T, strict=True):
        rate = np.zeros(4)
        for c in range(len(CLASSES)):  # quarters within each class, so a difference between classes has no effect
            chosen = np.flatnonzero(labels == c)
            for quarter, part in enumerate(np.array_split(chosen[np.argsort(values[chosen], kind="stable")], 4)):
                rate[quarter] += wrong[part].mean() / len(CLASSES)
        found[key] = np.round(rate, 4).tolist()
    sure = p.max(axis=1) >= 0.9
    return {
        "error_rate_by_quarter": found,
        "confident_errors": int((wrong & sure).sum()),
        "confident_answers": int(sure.sum()),
        "most_confident_errors": rows.file.to_numpy()[wrong][np.argsort(-p[wrong].max(axis=1))][:60].tolist(),
    }


def reference_arrays():
    """The values of the novelty test with both reference sets, from the step `reference`."""
    found = {}
    for network in NETWORKS:
        with np.load(MEASURED / f"reference/{network}.npz") as arrays:
            found[network] = {k: arrays[k] for k in arrays.files}
    return found


def familiar(stored, references, cell, name):
    """Which photographs the novelty test accepts, for a test fitted on PlantVillage and for one fitted in the field."""
    if name == "source":
        values = {r: references[cell.network][f"{r}/source"] for r in ("plantvillage", "field")}
    else:
        where, rows = ("plantdoc" if name in EXPLORATORY else "target"), stored.rows(name)
        values = {"plantvillage": stored.arrays[f"{cell.network}/scores/{where}/novelty_p"][rows]}
        values["field"] = references[cell.network][f"field/{where}"][rows]
    return {reference: p >= operating.LEVEL for reference, p in values.items()}


def truth_of(stored, name):
    return {"labels": stored.labels, "groups": stored.leaves} if name == "source" else stored.set(name)


def operation(stored, references, cells, settings, largest):
    """Certificates, measures with both weights, and the policies for abstention, for the methods in focus."""
    found, names = {}, ("source", "test", "replication", "plantdoc")
    for cell in cells:
        known = stored.set("calibration")
        p = {n: stored.held_out(cell) if n == "source" else stored.p(cell, n) for n in (*names, *SETS)}
        correct = right(p["calibration"], known["labels"])
        stated = {n: v.max(axis=1) for n, v in p.items()}
        certified = operating.certificates(
            correct, stated["calibration"], stated["selection"], known["groups"], settings, len(cells), largest
        )
        threshold = certified[str(max(settings["risks"]))]["group"]
        entry = {"threshold": threshold, "certificates": certified, "policies": {}, "weights": {}}
        accepted = familiar(stored, references, cell, "calibration")
        chosen = operating.policies(stated["calibration"], accepted, threshold)
        rows = operating.representatives(known["groups"])
        for policy, answered in chosen.items():  # the certificate of the complete policy at the same threshold
            result = operating.certificate(correct[rows], answered[rows], 1, max(settings["risks"]))
            entry["policies"][policy] = {"calibration": dict(zip(("answers", "errors", "p"), result, strict=True))}
        sums = certified[str(max(settings["risks"]))]["sums over groups"]
        entry["sums over groups"] = {"threshold": sums}
        for name in names:
            truth = truth_of(stored, name)
            accepted = familiar(stored, references, cell, name)
            for policy, answered in operating.policies(stated[name], accepted, threshold).items():
                measured = operating.measures(p[name], answered=answered, **truth)
                entry["policies"][policy][name] = {k: measured[k] for k in ("coverage", "risk")} | {
                    "coverage_by_class": [
                        float(answered[truth["labels"] == c].mean()) if (truth["labels"] == c).any() else None
                        for c in range(len(CLASSES))
                    ]
                }
            if name in ("test", "replication"):
                answered = operating.policies(stated[name], {}, sums)["threshold"]
                measured = operating.measures(p[name], answered=answered, **truth)
                entry["sums over groups"][name] = {k: measured[k] for k in ("coverage", "risk", "risk_by_class")}
                answered = operating.policies(stated[name], {}, threshold)["threshold"]
                entry["weights"][name] = {
                    title: operating.measures(p[name], answered=answered, by_group=by_group, **truth)
                    for title, by_group in (("photographs", False), ("groups", True))
                }
        found[cell.name] = entry
    return found


def label_uncertainty(found):
    """Which shares of exchanged blight labels would reconcile the two collections, for every method in focus."""
    result = {}
    for cell, entry in found.items():
        first, second = (entry[n]["identification"]["value"] for n in ("test", "replication"))
        result[cell] = {
            "identification": [first, second],
            "exchange_rate": labels.exchange_rate(second, first),
            "corrected": {str(q): [labels.corrected(first, q), labels.corrected(second, q)] for q in (0.05, 0.1, 0.2)},
        }
    return result


def acquisition(stored):
    """Balanced accuracy of a classifier that reads only four global properties of a photograph, across groups.

    The properties are the brightness, the contrast, the sharpness and the share of green pixels. They say nothing
    about a lesion, so an accuracy above chance measures how far the acquisition alone separates the classes.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    found, blights = {}, [c for c in range(len(CLASSES)) if CLASSES[c] != "healthy"]
    for name in ("test", "replication"):
        x, truth = np.log1p(stored.arrays["mobilenet/properties"][stored.rows(name)]), stored.set(name)
        found[name] = {}
        for title, rows in (("three classes", slice(None)), ("the two blights", np.isin(truth["labels"], blights))):
            known, groups = truth["labels"][rows], truth["groups"][rows]
            regression = LogisticRegression(class_weight="balanced", tol=1e-8, max_iter=5000)
            model = make_pipeline(StandardScaler(), regression)
            order = StratifiedGroupKFold(5, shuffle=True, random_state=0)
            named = cross_val_predict(model, x[rows], known, groups=groups, cv=order)
            found[name][title] = metrics.interval(named == known, known, groups)
    return found


def day_dependence(stored, found, roles, settings, largest):
    """How the results depend on the days of the photographs. Only the first collection has enough known days."""
    dates, healthy = stored.targets.day.fillna("").to_numpy(str), CLASSES.index("healthy")
    test = stored.set("test") | {"days": dates[stored.rows("test")], "healthy": healthy}
    truth, pairs = test["labels"], comparisons()
    pairs["final method against baseline"] = [roles["final"]], [roles["baseline"]]
    known, risk = {}, max(settings["risks"])
    for name in ("test", "replication"):
        table = stored.targets[stored.rows(name)].drop_duplicates("group")
        groups = table.groupby(["label", "day"], dropna=False).size()
        known[name] = {c: {} for c in CLASSES}
        for (c, day), count in groups.items():
            known[name][c][day if isinstance(day, str) else "unknown"] = int(count)

    def part(cell, name):
        p, rows = stored.p(cell, name), stored.rows(name)
        correct = right(p, stored.classes[rows])
        return {"right": correct, "score": p.max(axis=1), "groups": stored.groups[rows], "days": dates[rows]}

    chosen, parts = list(dict.fromkeys(roles.values())), ("calibration", "test", "selection")
    compared = {}
    for title, (new, old) in pairs.items():
        values = difference(found, "test", truth, new, old)
        compared[title] = days.accuracy(values, **test) | {
            "exchange of days": days.exchange_by_day(values, truth, test["days"])
        }
    return {
        "groups": known,
        "methods": {c.name: days.accuracy(right(found[c]["test"], truth), **test) for c in chosen},
        "comparisons": compared,
        "risk": risk,
        "threshold without the day": {
            c.name: days.transferred(*(part(c, n) for n in parts), risk, settings["alpha"], largest) for c in chosen
        },
        "days needed": {str(r): days.days_needed(r, settings["alpha"]) for r in settings["risks"]},
        "smallest limit": {str(m): days.smallest_limit(m, settings["alpha"]) for m in (3, 6, 9)},
    }


def joined(stored, pause):
    """A name for every photograph that is shared by all groups of its class between which nobody paused longer.

    Groups without a known time keep their own name, so the result is a lower bound for the dependence there.
    """
    known = pd.read_csv(TIMES)
    names = {}
    for (collection, label), part in known.groupby(["collection", "label"]):
        numbers = chains(part.start, part.end, pause)
        names |= {g: f"{collection} {label} {n}" for g, n in zip(part.group, numbers, strict=True)}
    return np.array([names.get(g, g) for g in stored.groups])


def longer_pauses(stored, found, roles, settings):
    """Certificates and hypotheses if groups of one class that follow each other closely count as one group."""
    risk, result = max(settings["risks"]), {}
    for pause in PAUSES:
        names = joined(stored, pause)
        rows = stored.rows("calibration")
        sizes = np.unique(names[rows], return_counts=True)[1]
        entry = {"calibration groups": len(sizes), "most photographs of a group": int(sizes.max()), "evidence": {}}
        for cell in dict.fromkeys(roles.values()):
            p, threshold = stored.p(cell, "calibration"), max(thresholds(stored.p(cell, "selection").max(axis=1)))
            known = right(p, stored.classes[rows]), p.max(axis=1), names[rows]
            entry["evidence"][cell.name] = evidence_of_risk(*known, threshold, risk, int(sizes.max()))
        for name in ("test", "replication"):
            rows = stored.rows(name)
            truth = {"labels": stored.classes[rows], "groups": names[rows]}
            entry[name] = {"groups": len(np.unique(names[rows])), "hypotheses": hypotheses(found, name, **truth)}
        result[str(pause)] = entry
    return result


def focus(stored):
    """The methods on which the report focuses: the baseline, and the ones chosen on the target and on the source."""
    cells, truth = matrix(), stored.set("selection")["labels"]
    final = choose({cell: {"selection": stored.p(cell, "selection")} for cell in cells}, truth)

    def at_home(cell):
        correct = right(stored.held_out(cell), stored.labels)
        return metrics.class_means(correct, stored.labels), -cells.index(cell)

    return {"baseline": BASELINE, "final": final, "chosen on PlantVillage": max(cells, key=at_home)}


def promotion(rules, stored, references, roles):
    """The external criteria, decided again from the stored evidence of the three bundles.

    `field reference` repeats the decision for the same answers with the novelty test that was fitted on the
    adaptation partition. No bundle contains this test, so the result describes the criteria and releases nothing.
    """
    described = json.loads((MEASURED / "deployment.json").read_text(encoding="utf-8"))
    kept = {k: External.load(MEASURED / "evidence", v["evidence"]) for k, v in described["bundles"].items()}
    found = {"candidate": kept["final"].model, "served": kept["baseline"].model, "alone": {}}
    decision, threshold = decide(kept["final"], kept["baseline"], rules, TARGETS)
    found |= {"promoted": decision.release, "threshold": threshold, "checks": decision.checks}
    found["field reference"], rows = {}, {name: i for i, name in enumerate(stored.targets.sha256)}
    for title, evidence in kept.items():
        familiarity = references[roles[title].network]["field/target"][[rows[name] for name in evidence.photographs]]
        other = replace(evidence, familiarity=familiarity.astype(np.float64))
        for key, measured in (("alone", evidence), ("field reference", other)):
            decision, threshold = decide(measured, None, rules, TARGETS)
            found[key][title] = {"promoted": decision.release, "threshold": threshold, "checks": decision.checks}
    return found


def main():
    settings = load_params(HOME / "params.yaml")
    stored, cells = Stored(), matrix()
    sets = {name: stored.set(name) for name in SETS + EXPLORATORY}
    found = {cell: {name: stored.p(cell, name) for name in sets} for cell in cells}
    from_source = source_table(stored)
    roles = focus(stored)
    chosen = list(dict.fromkeys(roles.values()))
    by_part = {c.name: {n: parts(found[c][n], **sets[n]) for n in ("test", "replication")} for c in cells}
    references, largest = reference_arrays(), settings["promotion"]["group"]
    results = {
        "matrix": table(found, sets),
        "source": from_source,
        "hypotheses": {n: hypotheses(found, n, **sets[n]) for n in ("test", "replication")},
        "contrasts": contrasts(found, sets, roles),
        "parts": by_part,
        "exploratory": exploratory(stored, sets),
        "focus": {k: c.name for k, c in roles.items()},
        "selective": {c.name: selective(stored, c, settings["selective"]) for c in chosen},
        "operation": operation(stored, references, chosen, settings["selective"], largest),
        "promotion": promotion(settings["promotion"], stored, references, roles),
        "days": day_dependence(stored, found, roles, settings["selective"], largest),
        "pauses": longer_pauses(stored, found, roles, settings["selective"]),
        "labels": label_uncertainty({c.name: by_part[c.name] for c in chosen}),
        "acquisition": acquisition(stored),
        "overlap": {n: json.loads((MEASURED / f"reference/{n}.json").read_text())["overlap"] for n in NETWORKS},
        "calibration": {c.name: calibration(stored, c, settings["conformal"]) for c in chosen},
        "reliability": {
            c.name: {n: reliability(stored.p(c, n), sets[n]["labels"]) for n in ("test", "replication")} for c in chosen
        },
        "novelty": novelty(stored),
        "counterfactual": counterfactual(stored),
        "severity": {Cell(n).name: by_severity(stored, Cell(n)) for n in NETWORKS},
        "errors": {c.name: {n: errors(stored, c, n) for n in ("test", "replication")} for c in chosen},
        "occlusion": occlusion.summary(),
        "networks": stored.records,
    }
    for name, value in results.items():
        (RESULTS / f"{name}.json").write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
    print({k: c.name for k, c in roles.items()})


if __name__ == "__main__":
    main()
