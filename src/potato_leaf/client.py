"""Asks a running service about a photograph. The web app and the tests use it.

POTATO_LEAF_API is the address of the service and POTATO_LEAF_TOKEN its access token, if it has one.
"""

import json
import os
import urllib.error
import urllib.request
import uuid


class NoAnswer(Exception):
    """The service gave no answer. The text says why, in words for the person who asked."""


def ask(photo, url=None, token=None, timeout=30):
    """Send the bytes of one photograph and return the answer of the service."""
    url = url or os.environ.get("POTATO_LEAF_API", "http://localhost:8000")
    token = token or os.environ.get("POTATO_LEAF_TOKEN")
    mark = uuid.uuid4().hex
    head = f'--{mark}\r\nContent-Disposition: form-data; name="image"; filename="photograph"\r\n\r\n'
    headers = {"Content-Type": f"multipart/form-data; boundary={mark}"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(f"{url}/predict", head.encode() + photo + f"\r\n--{mark}--\r\n".encode(), headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as answer:
            return json.load(answer)
    except urllib.error.HTTPError as error:
        try:
            reason = json.load(error)["error"]
        except (ValueError, KeyError, TypeError):
            reason = "The service could not answer."
        raise NoAnswer(reason) from error
    except OSError as error:
        raise NoAnswer("The service cannot be reached. Try again in a minute.") from error
