"""The tables of the report, written from the results: python -m potato_leaf.shift.tables.

The tests compare them with docs/research/report.md, so the report cannot quote other numbers.
"""

import json
from datetime import date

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
    if entry is None:
        return "no answers"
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
    head = ["Method", "Collection", "Macro F1 (%)", "Log loss", "Brier score", "Calibration error (%)"]
    rows = []
    for cell, role in focus(r).items():
        for name, collection in COLLECTIONS.items():
            e = r["matrix"][cell][name]
            scores = [f"{e['log_loss']:.2f}", f"{e['brier']:.2f}", percent(e["calibration_error"])]
            rows.append([role, collection, percent(e["macro_f1"]), *scores])
    return table(head, rows)


def classes(r):
    """Precision and recall of every class. The precision depends on the equal class proportions of the partitions."""
    head = ["Method", "Collection", *(f"{k}, {n.lower()} (%)" for k in ("Precision", "Recall") for n in NAMES)]
    rows = []
    for cell, role in focus(r).items():
        for name, collection in COLLECTIONS.items():
            e = r["matrix"][cell][name]
            rows.append([role, collection, *(percent(v) for k in ("precision", "recall") for v in e[k])])
    return table(head, rows)


def web(r):
    """Exploratory: the two classes of PlantDoc, for all images and for those without copies and conflicts."""
    names = ("plantdoc", "plantdoc, confirmed")
    sizes = [r["matrix"][r["focus"]["baseline"]][n]["photographs"] for n in names]
    head = ["Method", f"All {sizes[0]} images (%)", f"{sizes[1]} images with a confirmed class (%)"]
    return table(
        head, [[role, *(interval(r["matrix"][cell][n]["interval"]) for n in names)] for cell, role in focus(r).items()]
    )


def confusion(r, name):
    """The reference classes are the rows, for the baseline and the final method."""
    rows = []
    for role in ("baseline", "final"):
        counts = r["matrix"][r["focus"][role]][name]["confusion"]
        rows += [[ROLES[role], NAMES[i], *row] for i, row in enumerate(counts)]
    return table(["Method", f"Class, {COLLECTIONS[name]}", *(f"predicted {n.lower()}" for n in NAMES)], rows)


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


def rejections(r):
    """Answered photographs and rejected proportion of every class, for the certified limits that exist."""
    head = ["Method", "Photographs", "Risk limit (%)", "Coverage (%)", *(f"Rejected, {n.lower()} (%)" for n in NAMES)]
    names = {"source": "PlantVillage, held-out"} | COLLECTIONS
    rows = []
    for cell, role in focus(r).items():
        for entry in r["selective"][cell]["certified"]:
            if entry["threshold"] is not None:
                for name, title in names.items():
                    values = [percent(v) for v in (entry[name]["coverage"], *entry[name]["rejected_by_class"])]
                    rows.append([role, title, f"{100 * entry['risk']:.0f}", *values])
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
    """The external criteria for the final method against the baseline. Every value refers to photographs."""
    head = ["Criterion", "Observed difference or value", "Evidence or limit", "Satisfied"]
    rows = []
    for check in r["promotion"]["checks"]:
        last = f"{check['evidence']:.3g}" if "evidence" in check else f"limit {check['limit']}"
        value = "no answers" if check["value"] is None else check["value"]
        rows.append([check["check"], value, last, "yes" if check["passed"] else "no"])
    return table(head, rows)


def certificates(r):
    """Every certificate at once: the unit of the risk, all claims together, and the dependence on the random draw."""
    head = ["Method", "Risk limit (%)", "Threshold, groups", "Threshold, photographs", "Threshold, nine claims"]
    head += ["Draws with a certificate, groups (%)", "Draws with a certificate, photographs (%)", "All draws, groups"]
    rows = []
    for cell, role in focus(r).items():
        for limit, found in r["operation"][cell]["certificates"].items():
            values = [found[k] for k in ("group", "photograph", "group, all claims together")]
            drawn = [found[f"stability, {k}"]["found"] for k in ("group", "photograph")]
            values = ["none" if v is None else f"{v:.3f}" for v in (*values, found["stability, group"]["combined"])]
            rows.append([role, f"{100 * float(limit):.0f}", *values[:3], *map(percent, drawn), values[3]])
    return table(head, rows)


def sums(r):
    """The certificates from sums over groups, which need no random draw, and their thresholds on both collections."""
    limits = list(next(iter(r["operation"].values()))["certificates"])
    head = ["Method", *(f"Evidence, limit {100 * float(k):.0f}%" for k in limits), "Threshold, limit 20%"]
    head += ["Groups of one plant", "Coverage, 2023 (%)", "Risk, 2023 (%)", "Coverage, 2025 (%)", "Risk, 2025 (%)"]
    rows = []
    for cell, role in focus(r).items():
        entry = r["operation"][cell]
        evidence = [f"{entry['certificates'][k]['evidence at the strictest threshold']:.1f}" for k in limits]
        found, known = entry["sums over groups"], ["none"] + 5 * ["no threshold"]
        if found["threshold"] is not None:
            known = [f"{found['threshold']:.3f}", entry["certificates"]["0.2"]["groups of one plant"]]
            known += [interval(found[n][k]) for n in COLLECTIONS for k in ("coverage", "risk")]
        rows.append([role, *evidence, *known])
    return table(head, rows)


def risk_by_class(r):
    """The risk of the answers for every class, at the thresholds of `sums`."""
    head = ["Method", "Collection", "Risk of the answers (%)", *(f"{n} (%)" for n in NAMES)]
    rows = []
    for cell, role in focus(r).items():
        for name, title in COLLECTIONS.items():
            found = r["operation"][cell]["sums over groups"][name]
            if found["risk"] is not None:
                each = ["no answers" if v is None else percent(v) for v in found["risk_by_class"]]
                rows.append([role, title, percent(found["risk"]["value"]), *each])
    return table(head, rows)


def pauses(r):
    """Certificates and hypotheses if a group ends only after a longer pause, which joins photographs of one plant."""
    roles = focus(r)
    head = ["Pause (s)", "Calibration groups", "Most photographs", *(f"Evidence, {v}" for v in roles.values())]
    head += ["Test groups", "H1, p", "H2, p", "H3, p"]
    rows = []
    for pause, entry in r["pauses"].items():
        evidence = [f"{entry['evidence'][cell]:.1f}" for cell in roles]
        p = [p_value(h["p_holm"]) for h in entry["test"]["hypotheses"].values()]
        number = entry["calibration groups"], entry["most photographs of a group"]
        rows.append([int(float(pause)), *number, *evidence, entry["test"]["groups"], *p])
    return table(head, rows)


def neighbours(r):
    """Pairs of similar photographs in different partitions, for every limit of the similarity."""
    found = r["neighbours"]["similar pairs in different partitions"]
    kinds = sorted({k for entry in found.values() for k in entry["by partitions"]})
    head = ["Correlation at least", "Pairs", "With different classes", *kinds]
    rows = [
        [k, e["pairs"], e["with different classes"], *(e["by partitions"].get(n, 0) for n in kinds)]
        for k, e in found.items()
    ]
    return table(head, rows)


def day(text):
    return date.fromisoformat(text).strftime("%-d %B")


def recall_by_day(r):
    """The share of right answers for every class on every day of the test partition."""
    methods, known = r["days"]["methods"], r["days"]["groups"]["test"]
    rows = []
    for i, (name, title) in enumerate(zip(CLASSES, NAMES, strict=True)):
        for when, groups in known[name].items():
            cells = [methods[cell]["by class and day"][str(i)][when] for cell in focus(r)]
            values = [percent(c["value"]) for c in cells]
            rows.append([title, day(when), groups, cells[0]["photographs"], *values])
    return table(["Class", "Day in 2023", "Groups", "Photographs", *(f"{v} (%)" for v in focus(r).values())], rows)


COMPARED = {
    "H1 representation": "H1, representation",
    "H2 background randomization": "H2, background randomization",
    "H3 covariance alignment": "H3, covariance alignment",
    "final method against baseline": "Final method against baseline",
}


def units(r):
    """Accuracies and differences with the group and with the day as the unit."""
    head = ["Quantity", "Groups as units", "Days as units", "Days and groups resampled", "Ratio of standard errors"]
    head += ["p, equal days", "p, exchange of days"]
    rows, found = [], r["days"]
    named = [(role, found["methods"][cell]) for cell, role in focus(r).items()]
    for title, entry in (*named, *((t, found["comparisons"][k]) for k, t in COMPARED.items())):
        signed = "exchange of days" in entry
        first, second = (entry[k] for k in ("groups as units", "days as units"))
        both = entry["days and groups resampled"] | {"value": first["value"]}
        show = (lambda e: points(e | {"difference": e["value"]})) if signed else interval
        exchanged = p_value(entry["exchange of days"]["p"]) if signed else "does not apply"
        ratio = f"{entry['ratio of the standard errors']:.2f}"
        rows.append([title, *map(show, (first, second, both)), ratio])
        rows[-1] += [p_value(entry["homogeneity of the days"]), exchanged]
    return table(head, rows)


def left_out(r):
    """Results without each day, and a threshold that is certified without the day on which it is applied."""
    head = ["Day left out", "Class", "Baseline (%)", "Final method (%)", "Difference (points)", "Threshold"]
    head += ["Coverage of the day (%)", "Risk of the day (%)"]
    found, (baseline, final) = r["days"], (r["focus"][k] for k in ("baseline", "final"))
    threshold = found["threshold without the day"][final]["sums over groups"]["days"]
    rows = []
    for when, entry in threshold.items():
        a, b = (found["methods"][c]["without each day"][when] for c in (baseline, final))
        healthy = when in found["groups"]["test"]["healthy"]
        known = ["none", "no threshold", "no threshold"]
        if entry["threshold"] is not None:
            risk = "no answers" if entry["risk"] is None else percent(entry["risk"])
            known = [f"{entry['threshold']:.3f}", percent(entry["coverage"]), risk]
        rows.append([day(when), "healthy" if healthy else "both blights", percent(a), percent(b)])
        rows[-1] += [f"{100 * (b - a):+.1f}", *known]
    return table(head, rows)


def weights(r):
    """The same predictions with equal weights for photographs and with equal weights for groups."""
    head = ["Method", "Collection", "Weights", "Balanced accuracy (%)", "Brier score", "Calibration error (%)"]
    head += ["Coverage (%)", "Risk of the answers (%)"]
    rows = []
    for cell, role in focus(r).items():
        for name, collection in COLLECTIONS.items():
            for title, e in r["operation"][cell]["weights"][name].items():
                first = [percent(e["balanced_accuracy"]), f"{e['brier']:.2f}", percent(e["calibration_error"])]
                rows.append([role, collection, title, *first, interval(e["coverage"]), interval(e["risk"])])
    return table(head, rows)


POLICIES = {
    "none": "every photograph",
    "threshold": "threshold only",
    "novelty, plantvillage": "novelty test, PlantVillage",
    "novelty, plantvillage, and threshold": "novelty test, PlantVillage, and threshold",
    "novelty, field": "novelty test, field",
    "novelty, field, and threshold": "novelty test, field, and threshold",
}


def policies(r):
    """Coverage and risk of every policy on four sets of photographs."""
    sets = {"source": "PlantVillage"} | COLLECTIONS | {"plantdoc": "PlantDoc"}
    head = ["Method", "Diagnosis for", *(f"{title}: coverage / risk (%)" for title in sets.values())]
    rows = []
    for cell, role in focus(r).items():
        for policy, title in POLICIES.items():
            found, cells = r["operation"][cell]["policies"][policy], []
            for name in sets:
                risk = found[name]["risk"]
                last = "no answers" if risk is None else percent(risk["value"])
                cells.append(f"{percent(found[name]['coverage']['value'])} / {last}")
            rows.append([role, title, *cells])
    return table(head, rows)


def overlap(r):
    """Effective number of source photographs under the estimated density ratio, for every penalty."""
    penalties = list(next(iter(r["overlap"].values())))
    head = ["Representation", "Largest error of the domain classifier (%)"]
    head += [f"Penalty {int(p):,}" for p in penalties]
    rows = []
    for n in NETWORKS:
        found = r["overlap"][n]
        worst = max(max(v["errors"]) for v in found.values())
        rows.append([TITLES[n], percent(worst), *(f"{found[p]['effective']:.0f}" for p in penalties)])
    return table(head, rows)


def service(r):
    """Time and memory of the complete service on original field photographs, one processor thread."""
    steps = ("decoding", "preparation", "network", "served classifier", "novelty test")
    head = [
        "Method",
        "Bundle (MB)",
        "Median (ms)",
        "95th percentile (ms)",
        "Memory (MB)",
        *(f"{k.capitalize()} (ms)" for k in steps),
    ]
    rows = []
    for title, entry in r["deployment"]["bundles"].items():
        cost = entry["cost"]
        first = [entry["bundle_mb"], cost["latency_ms"], cost["latency_ms_95"], cost["memory_mb"]]
        rows.append([ROLES[title], *first, *(f"{cost['parts_ms'][k]:.1f}" for k in steps)])
    return table(head, rows)


def exchanged(r):
    """Accuracy of the identification of the blights if a share of the published labels were exchanged."""
    shares = list(next(iter(r["labels"].values()))["corrected"])
    head = ["Method", "Observed, 2023 / 2025 (%)", *(f"{100 * float(q):.0f}% exchanged (%)" for q in shares)]
    head += ["Proportion that reconciles both (%)"]
    rows = []
    for cell, role in focus(r).items():
        e = r["labels"][cell]
        pairs = [e["identification"], *(e["corrected"][q] for q in shares)]
        rate = "none" if e["exchange_rate"] is None else percent(e["exchange_rate"])
        rows.append([role, *(f"{percent(a)} / {percent(b)}" for a, b in pairs), rate])
    return table(head, rows)


def acquisition(r):
    """What brightness, contrast, sharpness and the share of green pixels reveal about the class."""
    tasks = ("three classes", "the two blights")
    rows = [[title, *(interval(r["acquisition"][n][t]) for t in tasks)] for n, title in COLLECTIONS.items()]
    return table(["Collection", "Three classes (%)", "The two blights (%)"], rows)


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


def execution(r):
    """The machines, times and memory of the execution that generated the committed results."""
    fits = ("Features of all images (min)", "Fits of all methods (min)", "Peak memory (MB)")
    head = ["Network", "Processor", *fits, "Largest difference between ONNX and PyTorch"]
    rows = []
    for n in NETWORKS:
        network = r["networks"][n]
        f = network["features"]
        processor = f"{f['machine']['processor']}, {f['machine']['cores']} cores"
        minutes = [round(s / 60) for s in (f["seconds"], sum(network["seconds"].values()))]
        rows.append([TITLES[n], processor, *minutes, f"{f['peak_memory_mb']:,}", f"{f['difference_from_torch']:.1e}"])
    return table(head, rows)


# The kinds of tests/compare_study.py in the words of the report
QUANTITIES = {
    "probability": "probability of a class for one photograph",
    "mean difference of the probabilities": "probabilities of one method, mean difference",
    "photographs with another class": "share of the photographs with another class",
    "score": "novelty score or property of a photograph, relative",
    "p-value of the novelty test": "p-value of the novelty test",
    "influence of a square": "influence of a covered square on the log odds",
    "share of photographs": "accuracy, recall, coverage or risk, with its interval",
    "count of predictions": "number of predictions in a table",
    "measure of the probabilities": "logarithmic loss, Brier score, calibration error or threshold",
    "p-value": "p-value of a comparison of methods",
    "quantity without a fixed scale": "evidence, effective number or distance of two distributions",
    "text, decision or number of the design": "text, decision, selected method or number of the design",
}


def reproduction(compared):
    """The limits and the largest differences of the comparisons that tests/compare_study.py recorded, by name."""
    rows, limits = [], {"count of predictions": "1, or 0.2% of the number", "quantity without a fixed scale": "2%"}
    for kind, words in QUANTITIES.items():
        found = [record["differences"][kind] for record in compared.values()]
        limit, shown = found[0]["limit"], [f"{f['largest']:.2g}" for f in found]
        if not limit:
            shown = ["different" if f["largest"] else "identical" for f in found]
        if kind == "quantity without a fixed scale":  # in percent of each value
            shown = [f"{2 * f['largest'] / f['limit']:.2g}%" for f in found]
        most = limits.get(kind, f"{limit:.2g}" if limit else "identical")
        rows.append([words, f"{found[0]['comparisons']:,}", most, *shown])
    return table(["Quantity", "Comparisons", "Limit", *compared], rows)


def everything(r):
    accuracies = (images, alignments, machines, hypotheses, contrasts, details, classes, web)
    thresholds = (recall_by_day, units, left_out, selective, certified, certificates, sums, risk_by_class, pauses)
    reliability = (rejections, weights, policies, calibration, overlap, novelty, neighbours)
    others = (parts, references, equal_shares, acquisition, exchanged, occlusion, promotion, cost, service, execution)
    made = {f.__name__: f(r) for f in (*accuracies, *thresholds, *reliability, *others)}
    return made | {f"confusion {n}": confusion(r, n) for n in COLLECTIONS}


if __name__ == "__main__":
    assert len(matrix()) == 30 and len(CLASSES) == len(NAMES)
    for name, text in everything(load()).items():
        print(f"\n{name}\n\n{text}")
