"""Run the service in a real Kubernetes cluster and break it on purpose.

    kind create cluster --name potato-leaf --config tests/kind.yaml --wait 120s
    python tests/check_kubernetes.py MODEL

The image potato-leaf-api:MODEL has to exist in Docker. While a client sends photographs without a pause,
the script moves to a second model, tries a model with a damaged file, rolls back, and kills a pod. It
writes results/kubernetes.json.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path

from benchmark import LINE, body

from potato_leaf.config import BUNDLE, RESULTS, ROOT
from potato_leaf.data import load_manifest, photo_path
from potato_leaf.train import build

URL, NAME, SPACE, CLUSTER = "http://localhost:30080", "potato-leaf-api", "potato-leaf", "potato-leaf"
NODE_PORT = f"""
apiVersion: v1
kind: Service
metadata: {{ name: from-outside, namespace: {SPACE} }}
spec:
  type: NodePort
  selector: {{ app: {NAME} }}
  ports: [{{ port: 80, targetPort: 8000, nodePort: 30080 }}]
"""


def run(*command, check=True, text=None):
    done = subprocess.run(command, input=text, capture_output=True, text=True)
    if check and done.returncode:
        raise SystemExit(f"{' '.join(command)}\n{done.stdout}{done.stderr}")
    return done


def kubectl(*arguments, **options):
    """Use the kubectl inside the node, so that its version always fits the cluster."""
    return run("docker", "exec", "-i", f"{CLUSTER}-control-plane", "kubectl", "-n", SPACE, *arguments, **options)


def rollout(seconds):
    return kubectl("rollout", "status", f"deployment/{NAME}", f"--timeout={seconds}s", check=False).returncode == 0


def python(pod, code):
    return kubectl("exec", pod, "--", "python", "-c", code, check=False)


class Client(threading.Thread):
    """Sends photographs on new connections and counts what comes back during each step."""

    def __init__(self):
        super().__init__(daemon=True)
        rows = load_manifest().sample(8, random_state=0).itertuples()
        self.bodies = [body(photo_path(row, "color").read_bytes()) for row in rows]
        self.step, self.counts, self.models, self.stop = "start", {}, {}, threading.Event()

    def run(self):
        number = 0
        while not self.stop.is_set():
            step = self.step
            counts = self.counts.setdefault(step, Counter())
            kind = {"Content-Type": f"multipart/form-data; boundary={LINE}"}
            request = urllib.request.Request(f"{URL}/predict", self.bodies[number % len(self.bodies)], kind)
            try:
                with urllib.request.urlopen(request, timeout=10) as answer:
                    self.models.setdefault(step, set()).add(json.load(answer)["model"])
                counts["answered"] += 1
            except OSError as error:
                counts["failed"] += 1
                print("  request failed:", error, flush=True)
            number += 1
            time.sleep(0.02)


def derive(model, tag, prepare):
    """An image like that of `model`, with files of the bundle replaced by those that `prepare` writes."""
    with tempfile.TemporaryDirectory() as folder:
        tag = prepare(Path(folder) / "bundle") or tag
        (Path(folder) / "Dockerfile").write_text(f"FROM {NAME}:{model}\nCOPY bundle/ ./artifacts/bundle/\n")
        run("docker", "build", "-q", "-t", f"{NAME}:{tag}", folder)
    return tag


def second_model(folder):
    return build(folder, versions=["color"])["version"]


def damaged_model(folder):
    """The released classifier with one changed bit."""
    folder.mkdir()
    content = bytearray((BUNDLE / "head.npz").read_bytes())
    content[len(content) // 2] ^= 1
    (folder / "head.npz").write_bytes(content)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--no-network-rules", action="store_true", help="for a kernel without the nftables module")
    args = parser.parse_args()
    following = derive(args.model, None, second_model)
    derive(args.model, "damaged", damaged_model)
    for tag in (args.model, following, "damaged"):
        run("kind", "load", "docker-image", f"{NAME}:{tag}", "--name", CLUSTER)

    run("docker", "cp", str(ROOT / "k8s"), f"{CLUSTER}-control-plane:/k8s")
    manifests = kubectl("kustomize", "/k8s").stdout.replace(f"{NAME}:MODEL", f"{NAME}:{args.model}")
    kubectl("apply", "-f", "-", text=manifests + "---" + NODE_PORT)
    assert rollout(120), kubectl("describe", "pods").stdout
    run(sys.executable, str(ROOT / "tests/check_container.py"), URL)
    print("the first rollout answers as the evaluated model")

    pod = kubectl("get", "pods", "-o", "name").stdout.split()[0]
    assert python(pod, "import os; assert os.getuid() == 10001").returncode == 0
    assert "Read-only file system" in python(pod, "open('/srv/x', 'w')").stderr
    dns = run("docker", "exec", f"{CLUSTER}-control-plane", "kubectl", "-n", "kube-system", "get", "service",
              "kube-dns", "-o", "jsonpath={.spec.clusterIP}").stdout  # fmt: skip
    connect = f"import socket; socket.create_connection(('{dns}', 53), 3)"
    closed = "timed out" in python(pod, connect).stderr
    if not closed and not args.no_network_rules:
        raise SystemExit("The pod can open connections, although the network policy forbids it.")
    print("the pod runs without root on a read-only disk; it", "cannot" if closed else "CAN", "open connections")

    client, facts = Client(), {"outgoing_connections_blocked": closed}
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
    pod = kubectl("get", "pods", "-o", "name", "--field-selector=status.phase=Running").stdout.split()[0]
    step("killed pod", lambda: kubectl("delete", pod, "--grace-period=0", "--force"), wait=60)
    client.stop.set()
    client.join()

    for name, counts in client.counts.items():
        facts.setdefault(name, {}).update(answered=counts["answered"], failed=counts["failed"])
    facts.pop("start", None)
    problems = [n for n in ("no change", "new model", "damaged model", "rollback") if facts[n]["failed"]]
    problems += [n for n in ("new model", "rollback", "killed pod") if not facts[n]["finished"]]
    if facts["damaged model"]["finished"] or not facts["damaged model"]["reason_in_the_log"]:
        problems.append("the damaged model was not stopped for the expected reason")
    if facts["killed pod"]["failed"] > 0.05 * facts["killed pod"]["answered"]:
        problems.append("too many requests lost after a pod was killed")
    if client.models["new model"] != {args.model, following} or client.models["damaged model"] != {following}:
        problems.append("the answers did not come from the expected models")
    (RESULTS / "kubernetes.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(facts, indent=1))
    raise SystemExit(f"Failed: {problems}" if problems else 0)


if __name__ == "__main__":
    main()
