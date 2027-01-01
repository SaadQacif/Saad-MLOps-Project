"""The two servers of the service: one for photographs, and a small one for health and metrics.

Each photograph takes a thread of the first server from the first byte of the request to the last byte of the answer.
A client that stops in the middle of a request would keep its thread for ever, and as many such clients as there are
threads would stop the service. `Worker` therefore closes a connection whose request is not finished in time. The
second server has its own threads, so that it answers when the first one is full.
"""

import contextlib
import os
import socket
import threading
import time

from gunicorn.workers.gthread import ThreadWorker
from werkzeug.serving import ThreadedWSGIServer, WSGIRequestHandler

UPLOAD = 60.0  # seconds for a complete request, enough for 15 MB at 2 Mbit/s
ADMIN_SILENCE = 5.0  # seconds without a byte after which the second server closes a connection
ADMIN_THREADS = 64


class Worker(ThreadWorker):
    """A worker of Gunicorn that gives every request a limited time."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.limit = float(os.environ.get("POTATO_LEAF_UPLOAD_SECONDS", UPLOAD))
        self.started = {}

    def handle(self, conn):
        self.started[conn] = time.monotonic()
        try:
            return super().handle(conn)
        finally:
            self.started.pop(conn, None)

    def notify(self):
        """Gunicorn calls this at least once per second from the main thread."""
        super().notify()
        for conn, start in list(self.started.items()):
            if time.monotonic() - start > self.limit:
                with contextlib.suppress(OSError):  # the client was faster
                    conn.sock.shutdown(socket.SHUT_RDWR)


class AdminHandler(WSGIRequestHandler):
    timeout = ADMIN_SILENCE

    def log_request(self, *_):
        """The probes would fill the log."""


class AdminServer(ThreadedWSGIServer):
    """Serves an application on a second port with a limited number of threads."""

    daemon_threads = True

    def __init__(self, host, port, app):
        super().__init__(host, port, app, handler=AdminHandler)
        self.free = threading.BoundedSemaphore(ADMIN_THREADS)

    def process_request(self, request, client_address):
        if self.free.acquire(blocking=False):
            super().process_request(request, client_address)
        else:
            self.shutdown_request(request)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.free.release()

    def start(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()
