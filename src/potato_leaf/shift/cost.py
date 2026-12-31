"""Latency and memory of one network in a process of its own: python -m potato_leaf.shift.cost FILE."""

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

from ..backbone import Embedder


def peak_memory():
    """Peak resident memory in MB. Linux hands the peak of the parent to a child, so the kernel's own count is read."""
    status = Path("/proc/self/status")
    if status.exists():
        line = next(line for line in status.read_text().splitlines() if line.startswith("VmHWM"))
        return round(int(line.split()[1]) / 1024)
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def main(path):
    network = Embedder(path, threads=1)
    image, times = np.random.default_rng(0).normal(size=(1, 3, 224, 224)).astype(np.float32), []
    for _ in range(45):
        begun = time.perf_counter()
        network(image)
        times.append(1000 * (time.perf_counter() - begun))
    print(
        json.dumps(
            {
                "latency_ms": round(float(np.median(times[5:])), 1),
                "latency_ms_95": round(float(np.quantile(times[5:], 0.95)), 1),
                "memory_mb": peak_memory(),
            }
        )
    )


if __name__ == "__main__":
    main(sys.argv[1])
