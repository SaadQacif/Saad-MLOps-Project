"""Load test of a running service.

    python tests/benchmark.py http://localhost:8000 [--seconds 8] [--save "description of the machine"]

Clients send photographs one after another without a pause. Three kinds are sent: the 256-pixel photographs
of the data set, the same photographs enlarged to 12 megapixels, as a phone would send them, and the images
that need the most memory among all that the service accepts.
"""

import argparse
import io
import json
import threading
import time
import urllib.error
import urllib.request
from collections import Counter

import numpy as np
from PIL import Image

from potato_leaf.config import RESULTS
from potato_leaf.data import load_manifest, photo_path

LINE = "potato-leaf-boundary"


def body(photo):
    head = f'--{LINE}\r\nContent-Disposition: form-data; name="image"; filename="leaf.jpg"\r\n\r\n'
    return head.encode() + photo + f"\r\n--{LINE}--\r\n".encode()


def enlarge(photo):
    data = io.BytesIO()
    Image.open(io.BytesIO(photo)).resize((3464, 3464), Image.Resampling.BICUBIC).save(data, "JPEG", quality=90)
    return data.getvalue()


def costly():
    """A progressive JPEG with four colours, plain and as a file of 14 MB, and the largest WebP and PNG."""
    images = []
    for mode, size, options in (
        ("CMYK", 7071, {"format": "JPEG", "progressive": True, "subsampling": 0}),
        ("RGBA", 4000, {"format": "WEBP"}),
        ("RGBA", 4000, {"format": "PNG"}),
    ):
        data = io.BytesIO()
        Image.new(mode, (size, size)).save(data, **options)
        images.append(data.getvalue())
    return [images[0].ljust(14 * 2**20, b"0"), *images]


def health(url):
    """Milliseconds until the health check answers, which decides whether Kubernetes keeps the pod."""
    start = time.perf_counter()
    urllib.request.urlopen(f"{url}/health").read()
    return 1000 * (time.perf_counter() - start)


def memory(url):
    with urllib.request.urlopen(f"{url}/metrics") as answer:
        lines = answer.read().decode().splitlines()
    return next(float(x.split()[1]) for x in lines if x.startswith("process_resident_memory_bytes")) / 2**20


def load(url, admin, bodies, clients, seconds):
    """Latencies of the answers and the number of each status code."""
    codes, times, checks, begin = Counter(), [], [], time.perf_counter()
    end = begin + seconds

    def client(number):
        rng = np.random.default_rng(number)
        while (start := time.perf_counter()) < end:
            data = bodies[rng.integers(len(bodies))]
            kind = {"Content-Type": f"multipart/form-data; boundary={LINE}"}
            try:
                with urllib.request.urlopen(urllib.request.Request(f"{url}/predict", data, kind)) as answer:
                    answer.read()
                    codes[answer.status] += 1
                    times.append(time.perf_counter() - start)
            except urllib.error.HTTPError as error:
                codes[error.code] += 1
                time.sleep(0.1)
            except OSError:
                codes["no answer"] += 1
                time.sleep(0.1)

    def watch():
        while time.perf_counter() < end:
            checks.append((health(admin), memory(admin)))
            time.sleep(0.25)

    threads = [threading.Thread(target=client, args=(i,)) for i in range(clients)] + [threading.Thread(target=watch)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - begin
    p50, p95, p99 = (1000 * np.quantile(times, [0.5, 0.95, 0.99])).tolist()
    return {
        "clients": clients,
        "answers_per_second": round(len(times) / elapsed, 1),
        "p50_ms": round(p50, 1),
        "p95_ms": round(p95, 1),
        "p99_ms": round(p99, 1),
        "refused_busy": codes[503],
        "other_errors": sum(n for code, n in codes.items() if code not in (200, 503)),
        "slowest_health_check_ms": round(max(h for h, _ in checks), 1),
        "memory_mb": round(max(m for _, m in checks)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--admin", default="http://localhost:9000", help="address of the health check")
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--save", help="write results/benchmark.json with this description of the machine")
    args = parser.parse_args()
    rows = load_manifest().sample(16, random_state=0).itertuples()
    small = [photo_path(row, "color").read_bytes() for row in rows]
    results = {"machine": args.save, "seconds_per_test": args.seconds}
    kinds = {"256 pixels": small, "12 megapixels": [enlarge(p) for p in small[:4]], "largest accepted": costly()}
    for name, photos in kinds.items():
        results[name] = []
        for clients in args.clients:
            results[name].append(load(args.url, args.admin, [body(p) for p in photos], clients, args.seconds))
            print(name, results[name][-1], flush=True)
    errors = sum(r["other_errors"] for rows in results.values() if isinstance(rows, list) for r in rows)
    if args.save:
        (RESULTS / "benchmark.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
