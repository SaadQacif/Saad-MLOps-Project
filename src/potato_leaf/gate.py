"""Release check: every limit in params.yaml must hold for the measured results."""

import json

from .config import RESULTS, load_params


def checks(results, limits):
    model = results["models"]["network, all versions"]
    return {
        "unseen_leaves_balanced_accuracy_lower": model["color"]["balanced_accuracy"]["low"]
        >= limits["unseen_leaves_balanced_accuracy_lower"],
        "unseen_leaves_healthy_recall_lower": model["color"]["healthy_recall"]["low"]
        >= limits["unseen_leaves_healthy_recall_lower"],
        "new_background_accuracy_lower": model["swapped_test"]["accuracy"]["low"]
        >= limits["new_background_accuracy_lower"],
        "monitor_false_alarm_upper": results["monitor"]["alarms"]["color"] <= limits["monitor_false_alarm_upper"],
    }


def main():
    results = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf-8"))
    outcome = checks(results, load_params()["gate"])
    for name, passed in outcome.items():
        print(f"{'pass' if passed else 'FAIL'}  {name}")
    raise SystemExit(0 if all(outcome.values()) else 1)


if __name__ == "__main__":
    main()
