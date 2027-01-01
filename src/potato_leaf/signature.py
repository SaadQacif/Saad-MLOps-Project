"""Signatures of persons under decisions, made and verified by OpenSSH.

A checksum shows that a record was not altered by accident. It does not show who wrote the record, because everybody
can compute a checksum. A signature shows that the holder of a private key approved exactly this record. The functions
here call `ssh-keygen -Y`, which Git uses for signed commits as well, and contain no cryptography of their own.

The file of approvers has the format `allowed_signers` of OpenSSH: one line with a name, options and a public key.
"""

import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

NAMESPACE = "potato-leaf-registry"  # a signature for another purpose, such as a commit, is not valid here


class Invalid(Exception):
    """The record lacks a valid signature of an approver."""


def run(arguments, text):
    try:
        return subprocess.run(["ssh-keygen", "-Y", *arguments], input=text.encode(), capture_output=True)
    except OSError as error:
        raise Invalid(f"The program ssh-keygen of OpenSSH is not available: {error}") from error


def sign(text, key):
    """The signature of a text with the private key in the file `key`."""
    done = run(["sign", "-n", NAMESPACE, "-f", str(key)], text)
    if done.returncode:
        raise Invalid(f"The key {key} cannot sign: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout.decode()


def verify(text, signature, name, approvers, time):
    """Raise `Invalid` unless `name` was an approver at `time` and signed exactly this text."""
    if not (isinstance(name, str) and name.strip() and isinstance(signature, str)):
        raise Invalid("The record names no approver or has no signature.")
    when = datetime.fromisoformat(time).astimezone(UTC).strftime("%Y%m%d%H%M%SZ")
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "signature"
        file.write_text(signature, encoding="utf-8")
        options = ["-f", str(approvers), "-I", name, "-n", NAMESPACE, "-s", str(file), f"-Overify-time={when}"]
        if run(["verify", *options], text).returncode:
            raise Invalid(f"The signature is not a valid one of the approver {name}.")
