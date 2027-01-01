"""Latency and memory, each measured in a process of its own.

python -m potato_leaf.shift.cost NETWORK.onnx           one network on prepared inputs
python -m potato_leaf.shift.cost BUNDLE PHOTOGRAPH ...  the complete service on original photographs

The second command sends every photograph through the web service, from the upload to the JSON answer, and includes
the decoding, the preparation, the network, all classifiers, the novelty test, the abstention, the monitor and the
log. Only the transport over a network is missing. The parts are also timed one by one on the same photographs.
"""

import io
import json
import resource
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from ..backbone import Embedder

WARMING = 5  # answers that are not counted


def peak_memory():
    """Peak resident memory in MB. Linux hands the peak of the parent to a child, so the kernel's own count is read."""
    status = Path("/proc/self/status")
    if status.exists():
        line = next(line for line in status.read_text().splitlines() if line.startswith("VmHWM"))
        return round(int(line.split()[1]) / 1024)
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def milliseconds(work):
    begun = time.perf_counter()
    result = work()
    return 1000 * (time.perf_counter() - begun), result


def summary(times):
    return {"latency_ms": round(float(np.median(times)), 1), "latency_ms_95": round(float(np.quantile(times, 0.95)), 1)}


def network_cost(path):
    network = Embedder(path, threads=1)
    image = np.random.default_rng(0).normal(size=(1, 3, 224, 224)).astype(np.float32)
    times = [milliseconds(lambda: network(image))[0] for _ in range(40 + WARMING)]
    return summary(times[WARMING:]) | {"memory_mb": peak_memory()}


def parts(predictor, content):
    """Milliseconds of each step between the received file and the finished prediction."""
    from ..images import preprocess
    from ..predict import open_photo

    found = {}
    found["decoding"], image = milliseconds(lambda: open_photo(io.BytesIO(content)))
    found["preparation"], array = milliseconds(lambda: preprocess(image)[None])
    found["network"], x = milliseconds(lambda: predictor.network(array))
    found["served classifier"] = milliseconds(lambda: predictor.classifier.probabilities(x))[0]
    found["other classifiers"] = milliseconds(lambda: [m.probabilities(x) for m in predictor.others.values()])[0]
    found["novelty test"] = milliseconds(lambda: (predictor.novelty.p_value(x), predictor.novelty.bound(x)))[0]
    return found


def service_cost(bundle, photographs):
    from ..api import create_app
    from ..predict import Predictor
    from ..scope import LABORATORY

    contents = [Path(p).read_bytes() for p in photographs]
    predictor = Predictor(bundle, threads=1, scope=LABORATORY)
    with tempfile.TemporaryDirectory() as folder:
        http, times = create_app(predictor, Path(folder) / "log.jsonl").test_client(), []
        for content in contents[:1] * WARMING + contents:
            form = {"image": (io.BytesIO(content), "photograph.jpg")}
            time_, answer = milliseconds(lambda form=form: http.post("/predict", data=form))
            if answer.status_code != 200:
                raise SystemExit(f"The service refused a photograph: {answer.get_json()}")
            times.append(time_)
    memory = peak_memory()
    steps = [parts(predictor, content) for content in contents]
    return summary(times[WARMING:]) | {
        "memory_mb": memory,
        "photographs": len(contents),
        "file_mb": round(float(np.median([len(c) for c in contents])) / 2**20, 2),
        "parts_ms": {k: round(float(np.median([s[k] for s in steps])), 2) for k in steps[0]},
    }


if __name__ == "__main__":
    target, *files = sys.argv[1:]
    print(json.dumps(service_cost(target, files) if files else network_cost(target)))
