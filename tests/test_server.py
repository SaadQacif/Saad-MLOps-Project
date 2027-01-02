"""The two ports of the service as they run in the container: what each of them offers, and what slow clients can do."""

import io
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pytest
from PIL import Image

from potato_leaf.config import ROOT

pytestmark = pytest.mark.artifacts
LINE = "----leaf"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def ports(tmp_path_factory):
    """The service as the Dockerfile starts it, with four threads and a short limit for the upload."""
    public, admin = free_port(), free_port()
    setting = {"POTATO_LEAF_ADMIN_PORT": str(admin), "POTATO_LEAF_UPLOAD_SECONDS": "3", "POTATO_LEAF_DIAGNOSTICS": "1"}
    setting |= {"POTATO_LEAF_LOG": str(tmp_path_factory.mktemp("log") / "log.jsonl"), "POTATO_LEAF_TOKEN": "secret"}
    command = [sys.executable, "-m", "gunicorn", f"--bind=127.0.0.1:{public}", "--workers=1", "--threads=4"]
    command += ["--worker-class=potato_leaf.server.Worker", "--no-control-socket", "potato_leaf.api:create_app()"]
    service = subprocess.Popen(command, env=os.environ | setting, cwd=ROOT, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{admin}/health", timeout=1).read()
                break
            except OSError:
                time.sleep(0.25)
        yield public, admin
    finally:
        service.terminate()
        service.wait(20)


def ask(port, path, data=None, **headers):
    """The status and the body of an answer."""
    headers = {"Content-Type": f"multipart/form-data; boundary={LINE}"} | headers if data is not None else headers
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, headers)
    try:
        with urllib.request.urlopen(request, timeout=10) as answer:
            return answer.status, answer.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def upload(content):
    head = f'--{LINE}\r\nContent-Disposition: form-data; name="image"; filename="x"\r\n\r\n'
    return head.encode() + content + f"\r\n--{LINE}--\r\n".encode()


def test_the_administrative_port_has_two_addresses_and_no_other(ports):
    public, admin = ports
    assert json.loads(ask(admin, "/health")[1])["status"] == "ok"
    assert "potato_leaf_answers_total" in ask(admin, "/metrics")[1]
    photo = upload(b"no photograph")
    for path in ("/predict", "/diagnostics", "/", "/static/x", "/predict/", "//predict"):
        assert ask(admin, path, photo)[0] == ask(admin, path, photo, Authorization="Bearer secret")[0] == 404
        assert ask(admin, path)[0] == 404
    assert ask(admin, "/health", b"x")[0] == 405


def test_the_public_port_predicts_and_gives_no_metrics(ports):
    public, admin = ports
    photo = upload(b"no photograph")
    for path in ("/predict", "/diagnostics"):
        assert ask(public, path, photo)[0] == 401
        assert ask(public, path, photo, Authorization="Bearer secret")[0] == 400
    assert ask(public, "/metrics")[0] == 404 and ask(public, "/health")[0] == 200


def stall(port, sent):
    client = socket.create_connection(("127.0.0.1", port), timeout=20)
    client.sendall(sent)
    return client


PART = (
    b"Host: x\r\nAuthorization: Bearer secret\r\nContent-Type: multipart/form-data; boundary=b\r\nContent-Length: 99999"
)


@pytest.mark.parametrize("sent", [b"POST /pre", b"POST /predict HTTP/1.1\r\n" + PART + b"\r\n\r\nstart"])
def test_clients_that_stop_sending_cannot_hold_the_service(ports, sent):
    """Eight clients take all four threads and never finish. The service closes them and answers the next one."""
    public, admin = ports
    clients, start = [stall(public, sent) for _ in range(8)], time.monotonic()
    assert json.loads(ask(admin, "/health")[1])["status"] == "ok"
    assert ask(public, "/health")[0] == 200
    assert time.monotonic() - start < 15
    for client in clients:
        client.close()


def test_the_administrative_port_drops_a_client_that_does_not_ask(ports):
    _, admin = ports
    clients = [stall(admin, b"GET /hea") for _ in range(40)]
    time.sleep(6)
    assert ask(admin, "/health")[0] == 200
    for client in clients:
        client.close()


def test_no_request_waits_long_under_more_load_than_the_service_can_take(ports):
    """Seconds of work arrive at once. Every request gets an answer or a refusal, and none waits behind the others."""
    public, admin = ports
    data = io.BytesIO()
    Image.new("RGB", (6900, 6900), "green").save(data, "JPEG", progressive=True)

    def refused():
        return float(re.search(r'refused_total{reason="busy"} (\S+)', ask(admin, "/metrics")[1])[1])

    before = refused()

    def one(_):
        start = time.monotonic()
        code = ask(public, "/predict", upload(data.getvalue()), Authorization="Bearer secret")[0]
        return code, time.monotonic() - start

    alone = one(0)[1]
    with ThreadPoolExecutor(60) as pool:
        found = list(pool.map(one, range(60)))
    codes, work = [code for code, _ in found], 60 * alone / 2
    assert work > 4 and set(codes) == {200, 503}, (work, codes)
    assert max(seconds for _, seconds in found) < 1.5 + 4 * alone
    assert refused() - before == codes.count(503)
    assert ask(public, "/health")[0] == 200


def test_clients_that_keep_their_connection_open_after_the_answer_delay_nobody(ports):
    """Gunicorn itself waits up to two seconds for each of them in the thread that accepts all connections."""
    public, _ = ports
    clients = [stall(public, b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n") for _ in range(24)]
    start = time.monotonic()
    assert ask(public, "/health")[0] == 200
    assert time.monotonic() - start < 6
    assert all(client.recv(15) == b"HTTP/1.1 200 OK" for client in clients)
    for client in clients:
        client.close()
