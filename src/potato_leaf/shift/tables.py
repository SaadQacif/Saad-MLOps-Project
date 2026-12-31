"""The tables of the report, written from the results: python -m potato_leaf.shift.tables.

The tests compare them with docs/research/report.md, so the report cannot quote other numbers.
"""

import json

from .. import CLASSES
from .figures import IMAGES, MAPS, ROLES, TITLES
from .models import NETWORKS, Cell, matrix
from .summarise import RESULTS

NAMES = ("Early blight", "Late blight", "Healthy")
IMAGES_ALL = IMAGES | {
    "photometric": "Original and photometric",
    "background": "Original and random backgrounds",
}
COLLECTIONS = {"test": "Tanzania 2023", "replication": "Tanzania 2025"}


def load():
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in RESULTS.glob("*.json")}


def percent(value):
    return f"{100 * value + 1e-9:.1f}"


def interval(entry):
    return f"{percent(entry['value'])} ({percent(entry['low'])} to {percent(entry['high'])})"


def points(entry):
    values = (f"{100 * entry[k]:+.1f}".replace("+0.0", "0.0").replace("-0.0", "0.0") for k in ("low", "high"))
    return f"{100 * entry['difference']:+.1f} ({' to '.join(values)})"


def p_value(p):
    return "below 0.001" if p < 0.001 else f"{p:.3f}"


def table(head, rows):
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def accuracy(r, cells):
    """Balanced accuracy on held-out source leaves and on both targets."""
    head = ["Representation", "Method", "PlantVillage (%)", "Tanzania 2023 (%)", "Tanzania 2025 (%)"]
    rows = []
    for title, cell in cells:
        found = r["matrix"][cell.name]
        source = interval(r["source"][cell.name]["color"])
        rows.append([TITLES[cell.network], title, source, *(interval(found[n]["interval"]) for n in COLLECTIONS)])
    return table(head, rows)


def images(r):
    return accuracy(r, [(title, Cell(n, level)) for n in NETWORKS for level, title in IMAGES_ALL.items()])


def alignments(r):
    return accuracy(r, [(title, Cell(n, "all", m)) for n in NETWORKS for m, title in MAPS.items()])


def machines(r):
    names = {"none": "SVM, no alignment", "coral": "SVM, CORAL"}
    return accuracy(r, [(t, Cell(n, "all", m, "svm")) for n in NETWORKS for m, t in names.items()])


def hypotheses(r):
    head = ["Hypothesis", "Collection", "Difference (points)", "p", "p, adjusted"]
    rows = []
    for title in r["hypotheses"]["test"]:
        for name, collection in COLLECTIONS.items():
            entry = r["hypotheses"][name][title]
            rows.append([title, collection, points(entry), p_value(entry["p"]), p_value(entry["p_holm"])])
    return table(head, rows)


def contrasts(r):
    """Descriptive differences with their intervals. They are not tests, so no p-values are given."""
    head = ["Comparison", *(f"{c} (points)" for c in COLLECTIONS.values())]
    rows = []
    for title, entry in r["contrasts"].items():
        network, _, rest = title.partition(": ")
        name = f"{TITLES[network]}: {rest}" if rest else title[0].upper() + title[1:]
        rows.append([name, *(points(entry[c]) for c in COLLECTIONS)])
    return table(head, rows)


def focus(r):
    """The compared methods without repetitions, each with all of its roles."""
    found = {}
    for role, cell in r["focus"].items():
        found.setdefault(cell, []).append(ROLES[role])
    return {cell: " and ".join(roles) for cell, roles in found.items()}


def details(r):
    head = ["Method", "Collection", "Macro F1 (%)", *(f"Recall, {n.lower()} (%)" for n in NAMES)]
    head += ["Log loss", "Brier score", "Calibration error (%)"]
    rows = []
    for cell, role in focus(r).items():
        for name, collection in COLLECTIONS.items():
            e = r["matrix"][cell][name]
            recall = [percent(v) for v in e["recall"]]
            scores = [f"{e['log_loss']:.2f}", f"{e['brier']:.2f}", percent(e["calibration_error"])]
            rows.append([role, collection, percent(e["macro_f1"]), *recall, *scores])
    return table(head, rows)


def confusion(r, cell, name):
    rows = [[NAMES[i], *row] for i, row in enumerate(r["matrix"][cell][name]["confusion"])]
    return table([f"Class, {COLLECTIONS[name]}", *(f"predicted {n.lower()}" for n in NAMES)], rows)


def selective(r):
    head = ["Method", "Score", "Area, 2023", "Excess, 2023", "Area, 2025", "Excess, 2025"]
    names = {"maximum": "maximum probability", "margin": "margin", "entropy": "entropy"}
    names |= {"neighbours": "nearest neighbours", "mahalanobis": "Mahalanobis distance"}
    rows = []
    for cell, role in focus(r).items():
        for score, title in names.items():
            found = r["selective"][cell]["scores"][score]
            rows.append([role, title, *(f"{found[n][k]:.3f}" for n in COLLECTIONS for k in ("area", "excess"))])
    return table(head, rows)


def certified(r):
    head = ["Method", "Risk limit (%)", "Coverage, 2023 (%)", "Risk, 2023 (%)", "Coverage, 2025 (%)", "Risk, 2025 (%)"]
    rows = []
    for cell, role in focus(r).items():
        for entry in r["selective"][cell]["certified"]:
            limit = f"{100 * entry['risk']:.0f}"
            if entry["threshold"] is None:
                rows.append([role, limit, *["no threshold"] * 4])
                continue
            found = [entry[n][k] for n in COLLECTIONS for k in ("coverage", "risk")]
            rows.append([role, limit, *("none" if v is None else percent(v) for v in found)])
    return table(head, rows)


def calibration(r):
    head = ["Method", "Collection", "Calibration", "Temperature", "Log loss", "Calibration error (%)"]
    head += ["Coverage of 90% sets (%)", "Mean size of the sets"]
    names = {"none": "none", "source": "PlantVillage", "target": "Tanzania 2023"}
    rows = []
    for cell, role in focus(r).items():
        for name, collection in COLLECTIONS.items():
            found = r["calibration"][cell][name]
            for domain, title in names.items():
                t, sets = found["temperature"][domain], found["conformal"].get(domain)
                last = [percent(sets["coverage"]), f"{sets['mean_size']:.2f}"] if sets else ["not defined"] * 2
                scores = [f"{t['value']:.2f}", f"{t['log_loss']:.2f}", percent(t["calibration_error"])]
                rows.append([role, collection, title, *scores, *last])
    return table(head, rows)


def parts(r):
    """Detection of a disease and identification of the blight, for the compared cells and the mean alignment."""
    head = ["Representation", "Method"]
    head += [f"{part}, {c} (%)" for c in COLLECTIONS.values() for part in ("Detection", "Identification")]
    names = {Cell(n, "all", m): MAPS[m] for n in NETWORKS for m in ("none", "mean")}
    names = {Cell("mobilenet", "photometric"): IMAGES_ALL["photometric"]} | names
    rows = []
    for cell, title in names.items():
        found = r["parts"][cell.name]
        values = [interval(found[n][k]) for n in COLLECTIONS for k in ("detection", "identification")]
        rows.append([TITLES[cell.network], title, *values])
    return table(head, rows)


def references(r):
    """Exploratory: classifiers that were trained with labels of the target, as references for the representations."""
    head = ["Representation", "Labels used", "Tanzania 2023 (%)", "Tanzania 2025 (%)", "Identification, 2025 (%)"]
    rows = []
    for n in NETWORKS:
        for key, title in (("first", "Tanzania 2023, other days"), ("second", "Tanzania 2025, other groups")):
            found = r["exploratory"][n][f"labels of the {key} collection"]
            first = interval(found["test"]["accuracy"]) if "test" in found else "not evaluated"
            second = found["replication"]
            rows.append([TITLES[n], title, first, interval(second["accuracy"]), interval(second["identification"])])
    return table(head, rows)


def equal_shares(r):
    """Exploratory: alignment with source moments from equal numbers of photographs of every class."""
    head = ["Representation", "Alignment", "Tanzania 2023 (%)", "Tanzania 2025 (%)"]
    head += ["Against no alignment, 2023 (points)", "Against no alignment, 2025 (points)"]
    rows = []
    for n in NETWORKS:
        for method, title in MAPS.items():
            if method != "none":
                found = r["exploratory"][n][f"equal shares, {method}"]
                values = [interval(found[c]["accuracy"]) for c in COLLECTIONS]
                rows.append(
                    [TITLES[n], title, *values, *(points(found[c]["against no alignment"]) for c in COLLECTIONS)]
                )
    return table(head, rows)


def novelty(r):
    head = ["Representation", "Tanzania 2023 (%)", "Tanzania 2025 (%)", "PlantDoc (%)"]
    rows = [[TITLES[n], *(percent(v[k]["0.01"]) for k in (*COLLECTIONS, "plantdoc"))] for n, v in r["novelty"].items()]
    return table(head, rows)


def promotion(r):
    head = ["Criterion", "Mean difference or value", "Evidence or limit", "Satisfied"]
    rows = []
    for check in r["promotion"]["checks"]:
        last = f"{check['evidence']:.3g}" if "evidence" in check else f"{check['limit']}"
        rows.append([check["check"], check["mean"], last, "yes" if check["passed"] else "no"])
    return table(head, rows)


def occlusion(r):
    """Shares of the area and of the influence that fall on the background, by set of training images."""
    names = {"original": "original images", "background": "random backgrounds", "all": "served recipe"}
    head = ["Representation", "Area (%)", *(f"Influence, {name} (%)" for name in names.values())]
    rows = [
        [
            TITLES[n],
            percent(v["area of the background"]["value"]),
            *(interval(v["influence of the background"][k]) for k in names),
        ]
        for n, v in r["occlusion"].items()
    ]
    return table(head, rows)


def cost(r):
    head = ["Representation", "Outputs", "File (MB)", "Latency (ms)", "Memory (MB)", "Features, all images (min)"]
    rows = []
    for n in NETWORKS:
        f = r["networks"][n]["features"]
        one = f["one image on one thread"]
        rows.append(
            [TITLES[n], f["outputs"], f["file_mb"], one["latency_ms"], one["memory_mb"], round(f["seconds"] / 60)]
        )
    return table(head, rows)


def everything(r):
    made = {
        f.__name__: f(r) for f in (images, alignments, machines, hypotheses, contrasts, details, selective, certified)
    }
    made |= {
        f.__name__: f(r) for f in (calibration, novelty, parts, references, equal_shares, occlusion, promotion, cost)
    }
    return made | {f"confusion {n}": confusion(r, r["focus"]["final"], n) for n in COLLECTIONS}


if __name__ == "__main__":
    assert len(matrix()) == 30 and len(CLASSES) == len(NAMES)
    for name, text in everything(load()).items():
        print(f"\n{name}\n\n{text}")
