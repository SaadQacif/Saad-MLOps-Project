"""Checks a log of served predictions, and the accuracy of the diagnoses once true labels arrive.

    python -m potato_leaf.monitor --log predictions.jsonl [--labels labels.csv] [--pause SECONDS]

The service itself follows every prediction with `bets.Watch` and reports it in /metrics. This
command repeats the check on a stored log. `labels.csv` has the columns id and label. With `--pause`,
photographs that follow each other within this time count as one observation, since they may show the
same plant.

Exit codes: 0 no change found, 1 a change was found, 2 the log or the labels cannot be used, 3 too
few predictions to say anything.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from . import CLASSES
from .bets import Watch, e_value
from .config import ROOT, load_params

CODES = {"no change found": 0, "changed": 1, "unusable": 2, "too few predictions": 3}


class Unusable(Exception):
    pass


def is_record(record):
    """Does the record have every field that this module reads, with a possible value?"""

    def share(value):
        return isinstance(value, int | float) and not isinstance(value, bool) and 0 < value <= 1

    return (
        isinstance(record, dict)
        and all(isinstance(record.get(name), str) and record[name] for name in ("id", "model"))
        and record.get("label") in CLASSES
        and share(record.get("familiarity"))
        and share(record.get("familiarity_bound"))
        and all(isinstance(record.get(name), bool) for name in ("familiar", "answered"))
    )


def read_log(path):
    """Read every record and refuse the log at the first one that does not have the expected form."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise Unusable(f"The log cannot be read: {error}") from error
    records = {}
    for number, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
        except ValueError:
            record = None
        if not is_record(record) or record["id"] in records:
            raise Unusable(f"Line {number} of the log is not a prediction record.")
        records[record["id"]] = record
    return list(records.values())


def batches(records, pause):
    """The records in groups whose members arrived within `pause` seconds of the one before, or one by one."""
    try:
        times = [datetime.fromisoformat(r["time"]).timestamp() for r in records] if pause is not None else []
    except (KeyError, TypeError, ValueError) as error:
        raise Unusable(f"The log does not state when each photograph arrived: {error!r}") from error
    found = []
    for i, record in enumerate(records):
        if pause is not None and i and 0 <= times[i] - times[i - 1] <= pause:
            found[-1].append(record)
        else:
            found.append([record])
    return found


def check_photographs(records, settings, pause=None):
    """Has the kind of photograph changed since the latest model was put into service?"""
    records = [r for r in records if r["model"] == records[-1]["model"]] if records else []
    watch, seen, alarms, groups = Watch(settings["mean_run"]), 0, [], batches(records, pause)
    for batch in groups:
        seen += len(batch)
        if watch.add_batch([r["familiarity_bound"] for r in batch])[0]:
            alarms.append(seen)
    quiet = "no change found" if len(groups) >= settings["fewest"] else "too few predictions"
    return {
        "status": "changed" if alarms else quiet,
        "model": records[-1]["model"] if records else None,
        "predictions": len(records),
        "observations": len(groups),
        "alarms": len(alarms),
        "first_alarm_after": alarms[0] if alarms else None,
        "unfamiliar": sum(not r["familiar"] for r in records),
        "withheld": sum(not r["answered"] for r in records),
        "answers": dict(Counter(r["label"] for r in records if r["answered"])),
    }


def check_accuracy(records, labels, settings):
    """Is the accuracy of the diagnoses below the level promised at release?

    Photographs without a label are counted and not judged. The same holds for labelled ones without a diagnosis,
    because nobody received the output of the model for them.
    """
    from scipy import stats

    known = {r["id"]: r["label"] for r in records}
    unknown = [i for i in labels if i not in known]
    if unknown or not set(labels.values()) <= set(CLASSES):
        raise Unusable("The labels name a prediction or a class that the log does not have.")
    answered = {r["id"] for r in records if r["answered"]}
    withheld = sum(i not in answered for i in labels)
    labels = {i: label for i, label in labels.items() if i in answered}
    n = len(labels)
    if n < settings["fewest"]:
        return {"status": "too few predictions", "labelled": n, "withheld": withheld, "predictions": len(records)}
    wrong = [float(known[i] != label) for i, label in labels.items()]
    evidence = e_value(wrong, settings["accuracy"] - 1)
    interval = stats.binomtest(n - int(sum(wrong)), n).proportion_ci(0.95)
    return {
        "status": "changed" if evidence >= 1 / settings["alpha"] else "no change found",
        "labelled": n,
        "withheld": withheld,
        "predictions": len(records),
        "accuracy": round(1 - sum(wrong) / n, 4),
        "interval": [round(interval.low, 4), round(interval.high, 4)],
        "evidence_below": float(f"{evidence:.4g}"),
    }


def read_labels(path):
    try:
        with open(path, encoding="utf-8", newline="") as f:
            rows = [(row["id"], row["label"]) for row in csv.DictReader(f)]
    except (OSError, KeyError, ValueError) as error:
        raise Unusable(f"The labels cannot be read: {error!r}") from error
    if len(dict(rows)) != len(rows):
        raise Unusable("The labels name a prediction twice.")
    return dict(rows)


def main(argv=None):
    settings = load_params()["monitor"]
    parser = argparse.ArgumentParser(description="Check a log of served predictions.")
    parser.add_argument("--log", default=ROOT / "predictions.jsonl")
    parser.add_argument("--labels")
    parser.add_argument("--pause", type=float, help="seconds between photographs that count as one observation")
    args = parser.parse_args(argv)
    try:
        records = read_log(args.log)
        report = {"photographs": check_photographs(records, settings, args.pause)}
        if args.labels:
            report["accuracy"] = check_accuracy(records, read_labels(args.labels), settings)
    except Unusable as error:
        report = {"log": {"status": "unusable", "reason": str(error)}}
    print(json.dumps(report, indent=2))
    codes = [CODES[part["status"]] for part in report.values()]
    return 1 if 1 in codes else max(codes)


if __name__ == "__main__":
    sys.exit(main())
