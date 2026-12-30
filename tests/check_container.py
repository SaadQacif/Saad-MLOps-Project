"""Send photographs to a running service and compare its answers with the evaluated model."""

import json
import sys
import urllib.request
import uuid

import numpy as np

from potato_leaf import CLASSES
from potato_leaf.config import EMBEDDINGS
from potato_leaf.data import load_manifest, photo_path
from potato_leaf.predict import Predictor

url = sys.argv[1]


def post(path):
    mark = uuid.uuid4().hex
    head = f'--{mark}\r\nContent-Disposition: form-data; name="image"; filename="leaf.jpg"\r\n\r\n'
    body = head.encode() + path.read_bytes() + f"\r\n--{mark}--\r\n".encode()
    request = urllib.request.Request(f"{url}/predict", body, {"Content-Type": f"multipart/form-data; boundary={mark}"})
    with urllib.request.urlopen(request) as response:
        return json.load(response)


predictor = Predictor()
with urllib.request.urlopen(f"{url}/health") as response:
    assert json.load(response)["model"] == predictor.version, "The service runs another model."
rows = load_manifest().groupby("label").sample(20, random_state=1)
with np.load(EMBEDDINGS) as arrays:
    expected = predictor.head.probabilities(arrays["color"][rows.index])
answers = [post(photo_path(row, "color")) for row in rows.itertuples()]
served = np.array([[a["probabilities"][c] for c in CLASSES] for a in answers])
difference = np.abs(served - expected).max()
assert difference < 1e-3, f"Probabilities differ by up to {difference:.2g}."
print(f"{len(rows)} served answers agree with the evaluated model (largest difference {difference:.1e})")
