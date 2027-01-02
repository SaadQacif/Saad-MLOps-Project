"""Measurements of the running service: start, latency, capacity, memory, overload, failures and recovery.

    python tests/benchmark.py IMAGE [--quick]      the container image, with the limits of k8s/api.yaml
    python tests/benchmark.py --local [--quick]    the same server as a process of this machine, for development

Every part starts its own service. The container may use two processors and 1,536 MB, and the clients run on the other
processors of the same machine, so the times contain no network. Closed-loop clients send the next photograph when the
previous answer has arrived and measure the capacity. They send less when the service is slow, which hides the waiting
time of independent users. The open-loop test therefore sends at the times of a Poisson process, and the latency counts
from the planned time. `sent_late_p99_ms` shows whether the clients themselves kept to their plan. Without --quick, the
results are written to results/benchmark.json.
"""

import argparse
import contextlib
import http.client
import io
import json
import os
import platform
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from potato_leaf.config import FIELD, RESULTS, ROOT, load_params
from potato_leaf.data import load_manifest, photo_path
from potato_leaf.monitor import check_photographs

LINE = "potato-leaf-boundary"
MEMORY_MB, PROCESSORS = 1536, 2  # of the container, as in k8s/api.yaml
PEAK = """
import pathlib, sys
most = 0
for folder in pathlib.Path("/proc").glob("[0-9]*"):
    try:
        text = dict(line.split(":", 1) for line in (folder / "status").read_text().splitlines() if ":" in line)
    except OSError:
        continue
    if sys.argv[1] in (folder.name, text["PPid"].strip()) and "VmHWM" in text:
        most = max(most, int(text["VmHWM"].split()[0]))
print(most / 1024)
"""

# Photographs --------------------------------------------------------------------------------------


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


# The service --------------------------------------------------------------------------------------


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Service:
    """One running service, as a container or as a process, with further settings in the environment."""

    image = None  # of the container, or None for a process

    def __init__(self, log="/srv/log/predictions.jsonl", **settings):
        self.public, self.admin, self.folder = free_port(), free_port(), tempfile.TemporaryDirectory()
        self.log, self.settings = log, {k: str(v) for k, v in settings.items()}

    def __enter__(self):
        begin = time.perf_counter()
        if self.image:
            limits = [f"--memory={MEMORY_MB}m", f"--memory-swap={MEMORY_MB}m", f"--cpuset-cpus=0-{PROCESSORS - 1}"]
            limits += ["--read-only", "--tmpfs=/tmp:size=256m", "--tmpfs=/srv/log:uid=10001", "--cap-drop=ALL"]
            ports = [f"-p=127.0.0.1:{self.public}:8000", f"-p=127.0.0.1:{self.admin}:9000"]
            settings = [f"-e={k}={v}" for k, v in {"POTATO_LEAF_LOG": self.log, **self.settings}.items()]
            command = ["docker", "run", "-d", *limits, *ports, *settings, self.image]
            self.name = subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
        else:
            self.log = self.log.replace("/srv/log", self.folder.name)
            place = {"POTATO_LEAF_LOG": self.log, "POTATO_LEAF_ADMIN_PORT": str(self.admin)}
            fixed = {"OPENBLAS_NUM_THREADS": "1", "MALLOC_MMAP_THRESHOLD_": "1048576"}
            command = [sys.executable, "-m", "gunicorn", f"--bind=127.0.0.1:{self.public}", "--workers=1"]
            command += ["--threads=16", "--worker-class=potato_leaf.server.Worker", "--worker-tmp-dir=/dev/shm"]
            command += ["--no-control-socket", "potato_leaf.api:create_app()"]
            settings = os.environ | fixed | place | self.settings
            self.process = subprocess.Popen(
                command, env=settings, cwd=ROOT, stderr=subprocess.DEVNULL, start_new_session=True
            )
        self.wait()
        self.seconds_to_healthy = time.perf_counter() - begin
        return self

    def __exit__(self, *_):
        with contextlib.suppress(Exception):
            self.stop(signal.SIGKILL)
        if self.image:
            subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
        self.folder.cleanup()

    def wait(self, seconds=60):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            with contextlib.suppress(OSError, http.client.HTTPException):
                if self.ask("/health")[0] == 200:
                    return
            time.sleep(0.01)
        raise SystemExit("The service did not start.")

    def stop(self, number):
        """Send a signal and return the seconds until the service has ended."""
        begin = time.perf_counter()
        if self.image:
            subprocess.run(["docker", "kill", "-s", str(int(number)), self.name], check=True, capture_output=True)
            subprocess.run(["docker", "wait", self.name], check=True, capture_output=True)
        else:
            if number == signal.SIGKILL:  # the end of a container ends all of its processes
                os.killpg(self.process.pid, number)
            else:
                self.process.send_signal(number)
            self.process.wait()
        return time.perf_counter() - begin

    def ask(self, path, timeout=10):
        """Status and text of a page on the second port."""
        connection = http.client.HTTPConnection("127.0.0.1", self.admin, timeout=timeout)
        try:
            connection.request("GET", path)
            answer = connection.getresponse()
            return answer.status, answer.read().decode()
        finally:
            connection.close()

    def metric(self, name):
        lines = self.ask("/metrics")[1].splitlines()
        return sum(float(x.split()[-1]) for x in lines if x.split("{")[0].split()[0] == name)

    def health(self):
        begin = time.perf_counter()
        try:
            good = self.ask("/health")[0] == 200
        except (OSError, http.client.HTTPException):
            good = False
        return 1000 * (time.perf_counter() - begin) if good else float("inf")

    def python(self, code, *arguments):
        """Run a short program next to the service."""
        command = ["docker", "exec", self.name, "python"] if self.image else [sys.executable]
        return subprocess.run([*command, "-c", code, *arguments], check=True, capture_output=True, text=True).stdout

    def peak(self):
        """The largest resident memory of the worker until now, in MB, and of the whole container."""
        most = {"peak_mb": round(float(self.python(PEAK, "1" if self.image else str(self.process.pid))))}
        if self.image:
            text = self.python("print(open('/sys/fs/cgroup/memory.peak').read())")
            most["container_peak_mb"] = round(int(text) / 2**20)
        return most

    def records(self):
        return self.python("import sys; print(open(sys.argv[1]).read(), end='')", self.log)


def send(service, content, timeout=30):
    """The status of one request on a new connection, 0 without an answer, and its seconds."""
    begin, connection = time.perf_counter(), http.client.HTTPConnection("127.0.0.1", service.public, timeout=timeout)
    try:
        connection.request("POST", "/predict", content, {"Content-Type": f"multipart/form-data; boundary={LINE}"})
        answer = connection.getresponse()
        answer.read()
        status = answer.status
    except (OSError, http.client.HTTPException):
        status = 0
    finally:
        connection.close()
    return status, time.perf_counter() - begin


# Load ---------------------------------------------------------------------------------------------


def summary(answers, seconds):
    """Latencies in milliseconds of the answered requests, and what happened to the others."""
    codes = Counter(status for status, _ in answers)
    times = [1000 * t for status, t in answers if status == 200]
    found = {"answers_per_second": round(len(times) / seconds, 1)}
    for name, level in (("p50_ms", 0.5), ("p95_ms", 0.95), ("p99_ms", 0.99)):
        found[name] = round(float(np.quantile(times, level)), 1) if times else None
    lost = sum(n for status, n in codes.items() if status not in (200, 503))
    return found | {"answered": len(times), "refused_busy": codes[503], "other_errors": lost}


@contextlib.contextmanager
def watched(service):
    """Ask for the health four times per second. Kubernetes restarts a pod that does not answer for long."""
    found, done = {"slowest_health_check_ms": 0.0}, threading.Event()

    def watch():
        while not done.wait(0.25):
            found["slowest_health_check_ms"] = round(max(found["slowest_health_check_ms"], service.health()), 1)

    thread = threading.Thread(target=watch)
    thread.start()
    try:
        yield found
    finally:
        done.set()
        thread.join()


def closed(service, bodies, clients, seconds):
    """Every client sends the next photograph when it has the answer, and pauses for 0.1 seconds after a refusal."""
    begin, answers = time.perf_counter(), []

    def client(number):
        rng = np.random.default_rng(number)
        while time.perf_counter() < begin + seconds:
            answers.append(send(service, bodies[rng.integers(len(bodies))]))
            if answers[-1][0] != 200:
                time.sleep(0.1)

    with watched(service) as found:
        threads = [threading.Thread(target=client, args=(i,)) for i in range(clients)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    return summary(answers, time.perf_counter() - begin) | found


def opened(service, bodies, rate, seconds, seed=0, senders=1000):
    """Photographs arrive at the times of a Poisson process, whatever the service does."""
    rng = np.random.default_rng(seed)
    due = np.cumsum(rng.exponential(1 / rate, int(2 * rate * seconds) + 100))
    due, begin, late = due[due < seconds], time.perf_counter() + 0.1, []

    def one(moment):
        time.sleep(max(0.0, begin + moment - time.perf_counter()))
        late.append(1000 * (time.perf_counter() - begin - moment))
        status, _ = send(service, bodies[int(moment * 1e6) % len(bodies)])
        return status, time.perf_counter() - begin - moment

    with watched(service) as found, ThreadPoolExecutor(senders) as pool:
        answers = list(pool.map(one, due))
    sent = {
        "sent_per_second": round(len(due) / seconds, 1),
        "sent_late_p99_ms": round(float(np.quantile(late, 0.99)), 1),
    }
    return sent | summary(answers, seconds) | found


# The parts of the measurement ---------------------------------------------------------------------


def start(bodies, runs):
    """Seconds from the command until the health check succeeds, and the first answers."""
    healthy, first, later = [], [], []
    for _ in range(runs):
        with Service() as service:
            healthy.append(service.seconds_to_healthy)
            model = re.search(r'model_info{.*version="(\w+)"', service.ask("/metrics")[1])[1]
            first.append(1000 * send(service, bodies[0])[1])
            later.append(1000 * statistics.median(send(service, b)[1] for b in bodies))
    return {
        "model": model,
        "starts": runs,
        "seconds_to_healthy": [round(f(healthy), 2) for f in (min, statistics.median, max)],
        "first_answer_ms": [round(f(first), 1) for f in (min, statistics.median, max)],
        "later_answers_ms": [round(f(later), 1) for f in (min, statistics.median, max)],
    }


def capacity(bodies, clients, seconds, runs):
    """Closed-loop load. Each number of clients is repeated, and the table gives the median and the range."""
    rows = []
    with Service() as service:
        closed(service, bodies, 2, min(seconds, 3))
        for number in clients:
            found = [closed(service, bodies, number, seconds) for _ in range(runs)]
            row = {"clients": number}
            for key in found[0]:
                values = [f[key] for f in found]
                if key in ("refused_busy", "other_errors", "answered"):
                    row[key] = sum(values)
                elif key == "slowest_health_check_ms":
                    row[key] = max(values)
                else:
                    row[key], row[f"{key}_range"] = statistics.median(values), [min(values), max(values)]
            rows.append(row | service.peak())
            print("  ", rows[-1], flush=True)
    return rows


def arrivals(bodies, top, shares, seconds):
    """Open-loop load at shares of the capacity, each on a service that is idle again."""
    rows = []
    with Service() as service:
        closed(service, bodies, 2, min(seconds, 3))
        for share in shares:
            rows.append({"share_of_capacity": share} | opened(service, bodies, share * top, seconds))
            back = time.perf_counter()
            while send(service, bodies[0])[1] > 0.1 and time.perf_counter() < back + 30:
                pass
            rows[-1]["seconds_until_normal"] = round(time.perf_counter() - back, 2)
            print("  ", rows[-1], flush=True)
    return rows


def endurance(bodies, top, seconds, parts):
    """Constant load at 60% of the capacity: does the latency or the memory grow?"""
    with Service() as service:
        rows = []
        for i in range(parts):
            row = opened(service, bodies, 0.6 * top, seconds / parts, seed=i)
            row["resident_mb"] = round(service.metric("process_resident_memory_bytes") / 2**20, 1)
            rows.append(row)
        return {
            "seconds": seconds,
            "sent_per_second": round(0.6 * top, 1),
            "answered": sum(r["answered"] for r in rows),
            "refused_busy": sum(r["refused_busy"] for r in rows),
            "other_errors": sum(r["other_errors"] for r in rows),
            **{key: [r[key] for r in rows] for key in ("p50_ms", "p99_ms", "resident_mb")},
        }


def stalled(bodies, clients, limit):
    """Clients send half of a photograph and stop. How long does a normal client wait for an answer?"""
    with Service(POTATO_LEAF_UPLOAD_SECONDS=limit) as service, watched(service) as found:
        head = f"POST /predict HTTP/1.1\r\nHost: x\r\nContent-Type: multipart/form-data; boundary={LINE}\r\n"
        part, held = f"{head}Content-Length: {len(bodies[0])}\r\n\r\n".encode() + bodies[0][:1000], []
        for _ in range(clients):
            held.append(socket.create_connection(("127.0.0.1", service.public)))
            held[-1].sendall(part)
        time.sleep(1)
        begin, waits = time.perf_counter(), []
        while len(waits) < 20 and time.perf_counter() < begin + 20 * limit:
            status, seconds = send(service, bodies[0], timeout=10 * limit)
            waits += [(round(time.perf_counter() - begin, 1), round(1000 * seconds, 1))] if status == 200 else []
        for s in held:
            s.close()
    return found | {
        "stalled_clients": clients,
        "limit_seconds": limit,
        "seconds_until_the_first_answer": waits[0][0] if waits else None,
        "later_answers_ms": round(statistics.median(ms for _, ms in waits[1:]), 1) if waits[1:] else None,
    }


def failing_log(bodies, number):
    """Every write to the log fails."""
    with Service(log="/dev/full") as service:
        codes = Counter(send(service, bodies[i % len(bodies)])[0] for i in range(number))
        return {"sent": number, "answered": codes[200], "failures_counted": int(service.metric(
            "potato_leaf_failures_total"))}  # fmt: skip


def ended(bodies, number, clients=8):
    """The service receives a signal under load. Requests in progress should be answered after SIGTERM."""
    with Service() as service:
        stop, answers, times = threading.Event(), [], {}

        def client(k):
            while not stop.is_set():
                open_when_sent = "signal" not in times
                status, _ = send(service, bodies[k % len(bodies)])
                answers.append((open_when_sent, status))
                if status != 200:
                    time.sleep(0.01)

        threads = [threading.Thread(target=client, args=(k,)) for k in range(clients)]
        for thread in threads:
            thread.start()
        time.sleep(2)
        times["signal"] = True
        seconds = service.stop(number)
        stop.set()
        for thread in threads:
            thread.join()
    before = Counter(status for sent_before, status in answers if sent_before)
    return {
        "clients": clients,
        "seconds_until_the_end": round(seconds, 2),
        "answered": before[200],
        "sent_before_the_signal_and_lost": before[0],
    }


def restarts(photographs):
    """The evidence of a changed population is held in memory, and the log allows the same test without a loss."""
    alarm, evidence, known = "potato_leaf_change_alarms_total", "potato_leaf_change_evidence", []

    def until_alarm(service, rest):
        for count, photo in enumerate(rest, 1):
            send(service, body(photo))
            if service.metric(alarm):
                return count
        return None

    with Service() as service:
        alone = until_alarm(service, photographs)
    with Service() as service:
        for photo in photographs[: alone - 1]:
            send(service, body(photo))
        before = service.metric(evidence)
        known += service.records().splitlines()
    with Service() as service:
        after = service.metric(evidence)
        again = until_alarm(service, photographs[alone - 1 :])
        known += service.records().splitlines()
    combined = check_photographs([json.loads(line) for line in known], load_params()["monitor"])
    return {
        "photographs_until_the_alarm": alone,
        "evidence_before_the_restart": round(before, 4),
        "evidence_after_the_restart": round(after, 4),
        "photographs_with_a_restart_before_the_last_one": alone - 1 + again if again else None,
        "photographs_with_the_combined_log": combined["first_alarm_after"],
    }


def machine():
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    memory = Path("/proc/meminfo").read_text().split()[1]
    found = {
        "processor": next((x.split(": ")[1] for x in lines if x.startswith("model name")), platform.processor()),
        "processors": os.cpu_count(),
        "memory_gb": round(int(memory) / 2**20, 1),
        "system": platform.freedesktop_os_release()["PRETTY_NAME"],
        "kernel": platform.release(),
        "python": platform.python_version(),
    }
    if Service.image:
        ask = ["docker", "version", "--format", "{{.Server.Version}}"]
        found["docker"] = subprocess.run(ask, check=True, capture_output=True, text=True).stdout.strip()
        found["container"] = {"processors": PROCESSORS, "memory_mb": MEMORY_MB}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return found | {"commit": commit}


# The tables of docs/performance.md ----------------------------------------------------------------


def table(head, rows):
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in (head, ["---"] * len(head), *rows))


def tables(found, cluster):
    """The tables of docs/performance.md, which tests/test_docs.py compares with the page."""
    sizes = [(name, row) for name in ("256 pixels", "12 megapixels", "largest accepted") for row in found[name]]
    percentiles = ("p50_ms", "p95_ms", "p99_ms")
    head = ["Photographs", "Clients", "Answers per second", "Median (ms)", "95% (ms)", "99% (ms)"]
    loads = [
        [
            *(name, r["clients"], f"{r['answers_per_second']:.1f}", *(f"{r[k]:,.0f}" for k in percentiles)),
            *(f"{r['answered']:,}", f"{r['refused_busy']:,}", r["other_errors"], f"{r['container_peak_mb']:,.0f}"),
        ]
        for name, r in sizes
    ]
    planned = [
        [
            *(f"{r['share_of_capacity']:.0%}", f"{r['sent_per_second']:.1f}", f"{r['answers_per_second']:.1f}"),
            *(f"{r[k]:,.0f}" for k in percentiles),
            *(f"{r['answered']:,}", f"{r['refused_busy']:,}", r["other_errors"]),
        ]
        for r in found["arrivals"]
    ]
    titles = {
        "no change": "none",
        "new model": "rolling update to another model",
        "damaged model": "update to a model with one changed bit",
        "rollback": "rollback",
        "without Prometheus and MLflow": "Prometheus and MLflow stopped",
        "killed pod": f"{len(cluster['killed pod']['seconds_until_replaced'])} pods terminated without notice",
    }
    faults = [
        [title, r["seconds"], f"{r['answered']:,}", r["failed"], f"{r['longest_gap_seconds']:.2f}"]
        for title, r in ((t, cluster[k]) for k, t in titles.items())
    ]
    return {
        "loads": table([*head, "Answered", "Refused, 503", "Other errors", "Peak memory (MB)"], loads),
        "arrivals": table(
            ["Share of the capacity", "Sent per second", "Answers per second", *head[3:]]
            + ["Answered", "Refused, 503", "Other errors"],
            planned,
        ),
        "cluster": table(["Event", "Seconds", "Answered", "Failed", "Longest time without an answer (s)"], faults),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", nargs="?")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--quick", action="store_true", help="a short run that checks the program and writes nothing")
    args = parser.parse_args()
    if bool(args.image) == args.local:
        parser.error("name an image or use --local")
    Service.image, quick = args.image, args.quick
    if (os.cpu_count() or 1) > PROCESSORS:  # the clients leave the processors of the container alone
        os.sched_setaffinity(0, range(PROCESSORS, os.cpu_count()))
    rows = load_manifest().sample(16, random_state=0).itertuples()
    small = [photo_path(row, "color").read_bytes() for row in rows]
    bodies, big = [body(p) for p in small], [body(enlarge(p)) for p in small[:4]]
    web = sorted(p for p in FIELD.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    web = [web[i].read_bytes() for i in np.random.default_rng(0).permutation(len(web))]
    results = {"machine": machine()}

    def part(name, action):
        begin = time.perf_counter()
        results[name] = action()
        print(f"{name} ({time.perf_counter() - begin:.0f} s)", json.dumps(results[name]), flush=True)

    seconds, runs, clients = (2, 1, [1, 16]) if quick else (10, 3, [1, 2, 4, 8, 16, 32, 64])
    part("start", lambda: start(bodies, 2 if quick else 20))
    part("256 pixels", lambda: capacity(bodies, clients, seconds, runs))
    part("12 megapixels", lambda: capacity(big, clients[:: 1 if quick else 3], seconds, runs))
    part(
        "largest accepted",
        lambda: capacity([body(p) for p in costly()], [16] if quick else [1, 16, 64], 3 if quick else 15, 1),
    )
    top = max(r["answers_per_second"] for r in results["256 pixels"])
    shares = [0.5, 2.0] if quick else [0.25, 0.5, 0.75, 0.9, 1.2, 2.0]
    part("arrivals", lambda: arrivals(bodies, top, shares, 3 if quick else 30))
    part("endurance", lambda: endurance(bodies, top, 6 if quick else 900, 2 if quick else 15))
    part("stalled uploads", lambda: stalled(bodies, 64, 3 if quick else 10))
    part("failing log", lambda: failing_log(bodies, 20 if quick else 500))
    part("SIGTERM", lambda: ended(bodies, signal.SIGTERM))
    part("SIGKILL", lambda: ended(bodies, signal.SIGKILL))
    part("restart of the monitor", lambda: restarts(web))
    loads = [r for name in ("256 pixels", "12 megapixels", "largest accepted", "arrivals") for r in results[name]]
    problems = [r for r in [*loads, results["endurance"]] if r["other_errors"]]
    if results["failing log"]["answered"] != results["failing log"]["sent"]:
        problems.append(results["failing log"])
    if not results["stalled uploads"]["seconds_until_the_first_answer"]:
        problems.append(results["stalled uploads"])
    if results["SIGTERM"]["sent_before_the_signal_and_lost"]:
        problems.append(results["SIGTERM"])
    if not quick:
        (RESULTS / "benchmark.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    raise SystemExit(f"Unexpected: {problems}" if problems else 0)


if __name__ == "__main__":
    main()
