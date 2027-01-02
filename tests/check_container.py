"""Send photographs to a running service and compare its answers with the evaluated model.

    python tests/check_container.py http://localhost:8000 [--app]

With --app it also asks through the web app's container, and checks that the service recorded the photograph.
"""

import base64
import json
import subprocess
import sys
import urllib.request

import numpy as np

from potato_leaf import CLASSES
from potato_leaf.client import ask
from potato_leaf.config import EMBEDDINGS
from potato_leaf.data import load_manifest, photo_path
from potato_leaf.predict import Predictor

ASK = "import base64, sys; from potato_leaf.client import ask; print(ask(base64.b64decode(sys.stdin.read()))['id'])"
url = sys.argv[1]

predictor = Predictor()
with urllib.request.urlopen(f"{url}/health") as response:
    assert json.load(response)["model"] == predictor.version, "The service runs another model."
rows = load_manifest().groupby("label").sample(20, random_state=1)
with np.load(EMBEDDINGS) as arrays:
    embeddings = arrays["color"][rows.index]
answers = [ask(photo_path(row, "color").read_bytes(), url) for row in rows.itertuples()]


def largest_difference(expected, probabilities):
    return np.abs(np.array([[p[c] for c in CLASSES] for p in probabilities]) - expected).max()


given = np.array([a["answered"] for a in answers])
assert given.sum() >= 55, f"Only {given.sum()} of {len(rows)} photographs received a diagnosis."
withheld = [a for a in answers if not a["answered"]]
assert all(a["label"] is a["probabilities"] is a["others"] is None for a in withheld), "A withheld output was sent."
embeddings, answers = embeddings[given], [a for a in answers if a["answered"]]
difference = largest_difference(predictor.classifier.probabilities(embeddings), [a["probabilities"] for a in answers])
assert difference < 1e-3, f"Probabilities differ by up to {difference:.2g}."
for kind, model in predictor.others.items():
    found = largest_difference(model.probabilities(embeddings), [a["others"][kind] for a in answers])
    assert found < 0.03, f"Probabilities of {kind} differ by up to {found:.2g}."
print(f"{len(answers)} served answers agree with the evaluated model (largest difference {difference:.1e})")

if "--app" in sys.argv:
    compose = ["docker", "compose", "exec", "-T"]
    photo = base64.b64encode(photo_path(next(rows.itertuples()), "color").read_bytes()).decode()
    asked = subprocess.run([*compose, "app", "python", "-c", ASK], input=photo, capture_output=True, text=True)
    assert asked.returncode == 0, asked.stderr
    log = subprocess.run([*compose, "api", "cat", "log/predictions.jsonl"], capture_output=True, text=True).stdout
    assert asked.stdout.strip() in log.splitlines()[-1], "The service did not record the photograph from the web app."
    print("the web app gets its answers from the service, which records them")
