"""Checks whether recent photographs still look like the ones the model was trained on.

Every served photograph has a p-value from `novelty`. While nothing has changed, these p-values are
spread evenly between 0 and 1. The check compares a window of them with that even spread, using the
one-sided Kolmogorov-Smirnov test, and raises an alarm when they are too small.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from . import CLASSES
from .config import ROOT, load_params


def check(p_values, alpha):
    """Test one window. `share_unusual` is the part of the window below the 1% level."""
    p_values = np.asarray(p_values, dtype=float)
    test = stats.ks_1samp(p_values, stats.uniform.cdf, alternative="greater")
    return {
        "photographs": len(p_values),
        "p_value": float(test.pvalue),
        "share_unusual": float(np.mean(p_values < 0.01)),
        "alarm": bool(test.pvalue < alpha),
    }


def check_log(path, window, alpha):
    """Test the last `window` predictions of a log written by the API."""
    lines = Path(path).read_text(encoding="utf-8").splitlines() if Path(path).exists() else []
    records = [json.loads(line) for line in lines[-window:]]
    if len(records) < window:
        return {
            "photographs": len(records),
            "needed": window,
            "alarm": False,
            "status": "too few predictions",
        }
    report = check([r["familiarity"] for r in records], alpha)
    report["predicted"] = {c: sum(r["label"] == c for r in records) for c in CLASSES}
    report["status"] = "the photographs have changed" if report["alarm"] else "no change found"
    return report


def main():
    settings = load_params()["monitor"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", default=ROOT / "predictions.jsonl")
    parser.add_argument("--window", type=int, default=settings["window"])
    parser.add_argument("--alpha", type=float, default=settings["alpha"])
    args = parser.parse_args()
    report = check_log(args.log, args.window, args.alpha)
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if report["alarm"] else 0)


if __name__ == "__main__":
    main()
