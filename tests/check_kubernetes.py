"""Run everything in k8s/ in a real Kubernetes cluster and break it on purpose.

    kind create cluster --name potato-leaf --config tests/kind.yaml --wait 120s
    python tests/check_kubernetes.py MODEL

The images that `docker compose --profile tracking build` makes have to exist. The script checks that
the web app asks the service, that Prometheus finds the service and reports photographs from the web, and
that MLflow keeps its records when its pod is replaced. Then, while a client sends photographs without a
pause, it moves to a second model, tries a model with a damaged file, rolls back, removes Prometheus and MLflow, and
kills five pods, one after another. It writes results/kubernetes.json.
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from benchmark import LINE, body

from potato_leaf.config import BUNDLE, FIELD, RESULTS, ROOT
from potato_leaf.data import load_manifest, photo_path
from potato_leaf.train import build

APP = "potato-leaf-app:2.1.0"
URL, NAME, SPACE, CLUSTER = "http://localhost:30080", "potato-leaf-api", "potato-leaf", "potato-leaf"
KILLS = 5  # pods that are killed one after another
NODE, MLFLOW = f"{CLUSTER}-control-plane", "potato-leaf-mlflow:2.1.0"
ASK = "import base64, sys; from potato_leaf.client import ask; print(ask(base64.b64decode(sys.stdin.read()))['id'])"
NODE_PORT = f"""
apiVersion: v1
kind: Service
metadata: {{ name: from-outside, namespace: {SPACE} }}
spec:
  type: NodePort
  selector: {{ app: {NAME} }}
  ports: [{{ port: 80, targetPort: 8000, nodePort: 30080 }}]
"""
KIND = {"Content-Type": f"multipart/form-data; boundary={LINE}"}


def run(*command, check=True, text=None):
    done = subprocess.run(command, input=text, capture_output=True, text=True)
    if check and done.returncode:
        raise SystemExit(f"{' '.join(command)}\n{done.stdout}{done.stderr}")
    return done


def kubectl(*arguments, **options):
    """Use the kubectl inside the node, so that its version always fits the cluster."""
    return run("docker", "exec", "-i", NODE, "kubectl", "-n", SPACE, *arguments, **options)


def rollout(seconds, name=NAME):
    return kubectl("rollout", "status", f"deployment/{name}", f"--timeout={seconds}s", check=False).returncode == 0


def wait_for(condition, seconds, message):
    """Seconds until the condition holds."""
    start = time.monotonic()
    while not condition():
        if time.monotonic() - start > seconds:
            raise SystemExit(message)
        time.sleep(1)
    return round(time.monotonic() - start)


def ready():
    """The pods of the service that take requests."""
    query = '{range .items[*]}{.metadata.name} {.status.conditions[?(@.type=="Ready")].status}{"\\n"}{end}'
    rows = kubectl("get", "pods", "-l", f"app={NAME}", "-o", f"jsonpath={query}").stdout.splitlines()
    return {row.split()[0] for row in rows if row.endswith(" True")}


def kill():
    """Kill one pod without notice and return the seconds until two others are ready."""
    gone, start = sorted(ready())[0], time.monotonic()
    kubectl("delete", "pod", gone, "--grace-period=0", "--force")
    while len(ready() - {gone}) < 2:
        if time.monotonic() - start > 60:
            raise SystemExit("A killed pod was not replaced.")
        time.sleep(0.2)
    return round(time.monotonic() - start, 1)


def python(pod, code):
    return kubectl("exec", pod, "--", "python", "-c", code, check=False)


def send(content):
    request = urllib.request.Request(f"{URL}/predict", content, KIND)
    with urllib.request.urlopen(request, timeout=10) as answer:
        return json.load(answer)


def prometheus(query):
    """The values that Prometheus gives for a query, asked inside its pod."""
    url = "http://localhost:9090/api/v1/query?" + urllib.parse.urlencode({"query": query})
    answer = kubectl("exec", "deployment/potato-leaf-prometheus", "--", "wget", "-qO-", url, check=False).stdout
    return [float(r["value"][1]) for r in json.loads(answer)["data"]["result"]] if answer else []


def check_monitoring():
    """Prometheus finds both pods, stays quiet, and raises the alert when photographs from the web arrive."""
    alert = 'ALERTS{alertname="PotatoLeafPhotographsChanged", alertstate="firing"}'
    wait_for(lambda: prometheus("up") == [1, 1], 90, "Prometheus does not reach both pods.")
    quiet = not prometheus('ALERTS{alertstate="firing"}')
    for path in sorted(p for p in FIELD.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[::5]:
        send(body(path.read_bytes()))
    seconds = wait_for(lambda: prometheus(alert), 90, "Photographs from the web raised no alert.")
    return {"instances": 2, "quiet_before": quiet, "seconds_until_the_alert": seconds}


def check_app():
    """The web app gets its answer from the service, which counts and records the photograph."""
    pods = kubectl("get", "pods", "-l", f"app={NAME}", "-o", "name").stdout.split()
    read = "import urllib.request as u; print(u.urlopen('http://localhost:9000/metrics').read().decode())"

    def count():
        lines = "".join(python(pod, read).stdout for pod in pods).splitlines()
        return sum(float(line.split()[-1]) for line in lines if line.startswith("potato_leaf_answers_total"))

    before = count()
    photo = base64.b64encode(photo_path(next(load_manifest().itertuples()), "color").read_bytes()).decode()
    number = kubectl("exec", "-i", "deployment/potato-leaf-app", "--", "python", "-c", ASK, text=photo).stdout.strip()
    assert count() == before + 1, "The service did not count the photograph from the web app."
    assert any(number in kubectl("logs", pod).stdout for pod in pods), "The service did not record the photograph."
    return {"counted_and_recorded_by_the_service": True}


def check_tracking():
    """MLflow receives the experiments and still agrees with the registry after its pod is replaced."""

    def track(*arguments):
        forward = ["kubectl", "-n", SPACE, "port-forward", "--address=0.0.0.0", "deployment/potato-leaf-mlflow"]
        run("docker", "exec", NODE, "pkill", "-f", "port-forward", check=False)  # one to a pod that is gone
        run("docker", "exec", "-d", NODE, *forward, "30050:5000")
        time.sleep(3)
        here = {"MLFLOW_TRACKING_URI": "http://localhost:30050", "NO_PROXY": "localhost", "no_proxy": "localhost"}
        command = [sys.executable, "-m", "potato_leaf.track", *arguments]
        done = subprocess.run(command, env=os.environ | here, capture_output=True, text=True, timeout=120)
        if done.returncode:
            raise SystemExit(f"{done.stdout}{done.stderr}")

    track()
    kubectl("delete", "pod", "-l", "app=potato-leaf-mlflow")
    assert rollout(120, "potato-leaf-mlflow"), "MLflow did not come back."
    track("--check")
    return {"agrees_after_restart": True}


class Client(threading.Thread):
    """Sends photographs on new connections and counts what comes back during each step."""

    def __init__(self):
        super().__init__(daemon=True)
        rows = load_manifest().sample(8, random_state=0).itertuples()
        self.bodies = [body(photo_path(row, "color").read_bytes()) for row in rows]
        self.step, self.counts, self.models, self.stop = "start", {}, {}, threading.Event()
        self.gaps = {}  # the longest time between two answers during each step

    def run(self):
        number, latest = 0, time.monotonic()
        while not self.stop.is_set():
            step = self.step
            counts = self.counts.setdefault(step, Counter())
            try:
                answer = send(self.bodies[number % len(self.bodies)])
                self.models.setdefault(step, set()).add(answer["model"])
                counts["answered"] += 1
                now = time.monotonic()
                self.gaps[step], latest = max(self.gaps.get(step, 0), now - latest), now
            except OSError as error:
                counts["failed"] += 1
                print("  request failed:", error, flush=True)
            number += 1
            time.sleep(0.02)


def derive(model, tag, prepare):
    """An image like that of `model`, with files of the bundle replaced by those that `prepare` writes."""
    with tempfile.TemporaryDirectory() as folder:
        name = prepare(Path(folder) / "bundle")
        tag, setting = (name, f"ENV POTATO_LEAF_MODEL={name}\n") if name else (tag, "")
        (Path(folder) / "Dockerfile").write_text(f"FROM {NAME}:{model}\nCOPY bundle/ ./artifacts/bundle/\n{setting}")
        run("docker", "build", "-q", "-t", f"{NAME}:{tag}", folder)
    return tag


def second_model(folder):
    return build(folder, "svm")["version"]


def damaged_model(folder):
    """The released classifier with one changed bit."""
    folder.mkdir()
    content = bytearray((BUNDLE / "classifier.npz").read_bytes())
    content[len(content) // 2] ^= 1
    (folder / "classifier.npz").write_bytes(content)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--no-network-rules", action="store_true", help="for a kernel without the nftables module")
    args = parser.parse_args()
    following = derive(args.model, None, second_model)
    derive(args.model, "damaged", damaged_model)
    images = [f"{NAME}:{tag}" for tag in (args.model, following, "damaged")]
    run("kind", "load", "docker-image", *images, APP, MLFLOW, "--name", CLUSTER)

    run("docker", "exec", NODE, "mkdir", "-p", "/manifests")
    for folder in ("k8s", "monitoring"):
        run("docker", "cp", str(ROOT / folder), f"{NODE}:/manifests")
    manifests = kubectl("kustomize", "/manifests/k8s").stdout.replace(":MODEL", f":{args.model}")
    kubectl("apply", "-f", "-", text=manifests + "---" + NODE_PORT)
    for name in (NAME, "potato-leaf-app", "potato-leaf-prometheus", "potato-leaf-mlflow"):
        assert rollout(120, name), kubectl("describe", "pods", "-l", f"app={name}").stdout
    run(sys.executable, str(ROOT / "tests/check_container.py"), URL)
    print("the first rollout answers as the evaluated model")

    pod = kubectl("get", "pods", "-o", "name").stdout.split()[0]
    assert python(pod, "import os; assert os.getuid() == 10001").returncode == 0
    assert "Read-only file system" in python(pod, "open('/srv/x', 'w')").stderr
    dns = run("docker", "exec", NODE, "kubectl", "-n", "kube-system", "get", "service",
              "kube-dns", "-o", "jsonpath={.spec.clusterIP}").stdout  # fmt: skip
    connect = "import socket; socket.create_connection(('{}', {}), 3)"
    # the web app may ask the name server for an address on port 53, and reach nothing else of it
    closed = "timed out" in python(pod, connect.format(dns, 53)).stderr
    closed &= "timed out" in python("deployment/potato-leaf-app", connect.format(dns, 9153)).stderr
    if not closed and not args.no_network_rules:
        raise SystemExit("A pod can open connections, although the network policy forbids it.")
    print("the pod runs without root on a read-only disk; it", "cannot" if closed else "CAN", "open other connections")

    client, facts = Client(), {"outgoing_connections_blocked": closed}
    facts |= {"web_app": check_app(), "monitoring": check_monitoring(), "tracking": check_tracking()}
    print(facts, flush=True)
    client.start()

    def step(name, action, wait=0):
        client.step, start = name, time.monotonic()
        action()
        if wait:
            facts.setdefault(name, {})["finished"] = rollout(wait)
        time.sleep(3)
        facts.setdefault(name, {})["seconds"] = round(time.monotonic() - start - 3)
        print(name, facts[name], dict(client.counts[name]), client.models.get(name), flush=True)

    def image(tag):
        kubectl("set", "image", f"deployment/{NAME}", f"api={NAME}:{tag}")

    step("no change", lambda: time.sleep(5))
    step("new model", lambda: image(following), wait=120)
    kubectl("patch", "deployment", NAME, "-p", '{"spec":{"progressDeadlineSeconds":30}}')
    step("damaged model", lambda: image("damaged"), wait=60)
    logs = [kubectl("logs", p, check=False).stdout + kubectl("logs", p, check=False).stderr
            for p in kubectl("get", "pods", "-o", "name").stdout.split()]  # fmt: skip
    facts["damaged model"]["reason_in_the_log"] = any("does not match the checksum" in text for text in logs)
    step("rollback", lambda: kubectl("rollout", "undo", f"deployment/{NAME}"), wait=60)

    def remove_others():
        kubectl("scale", "deployment/potato-leaf-prometheus", "deployment/potato-leaf-mlflow", "--replicas=0")
        time.sleep(5)

    step("without Prometheus and MLflow", remove_others)
    step("killed pod", lambda: facts.update({"killed pod": {"seconds_until_replaced": [kill() for _ in range(KILLS)]}}))
    client.stop.set()
    client.join()

    for name, counts in client.counts.items():
        gap = round(client.gaps.get(name, 0), 2)
        facts.setdefault(name, {}).update(answered=counts["answered"], failed=counts["failed"], longest_gap_seconds=gap)
    facts.pop("start", None)
    planned = ("no change", "new model", "damaged model", "rollback", "without Prometheus and MLflow")
    problems = [n for n in planned if facts[n]["failed"]]
    problems += [n for n in ("new model", "rollback") if not facts[n]["finished"]]
    if facts["damaged model"]["finished"] or not facts["damaged model"]["reason_in_the_log"]:
        problems.append("the damaged model was not stopped for the expected reason")
    if facts["killed pod"]["failed"] > 0.05 * facts["killed pod"]["answered"]:
        problems.append("too many requests lost after a pod was killed")
    if client.models["new model"] != {args.model, following} or client.models["damaged model"] != {following}:
        problems.append("the answers did not come from the expected models")
    if not facts["monitoring"]["quiet_before"]:
        problems.append("an alert was raised before anything happened")
    (RESULTS / "kubernetes.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(facts, indent=1))
    raise SystemExit(f"Failed: {problems}" if problems else 0)


if __name__ == "__main__":
    main()
