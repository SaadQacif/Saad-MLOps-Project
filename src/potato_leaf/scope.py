"""The two scopes in which a model may be used, and the record that a service needs for the wider one.

`laboratory` means photographs of single leaves on a uniform background, as in the training data. `field` means
photographs taken on a farm. Only the registry can release a model for the field, after it has measured the stored
model on field photographs. It writes the release record, which the service compares with the model it holds.
"""

import json
from pathlib import Path

from .config import ROOT, digest

SCOPES = LABORATORY, FIELD = "laboratory", "field"
RECORD = ROOT / "artifacts/release.json"


class NotCleared(Exception):
    """The record does not allow this model in the field."""


def threshold(record, model, description):
    """The abstention threshold with which `model` was released for the field.

    `description` is the SHA-256 of the model's bundle.json. The record is one line of the history of the registry, so
    it carries its own checksum. This finds a wrong, damaged or edited record. It does not stop a person who can write
    a record with a fitting checksum. The registry verifies the signature of the approver before it writes the record,
    and the attestation of the image shows which workflow put the record there.
    """
    try:
        event = json.loads(Path(record).read_text(encoding="utf-8"))
        content = {k: v for k, v in event.items() if k != "sum"}
        fits = (
            event["sum"] == digest(content)
            and (event["action"], event["model"], event["bundle"]) == ("release", model, description)
            and event.get("scope") == FIELD
            and event["failed"] == []
            and len(event["external"]["evidence"]) == len(event["external"]["review"]) == 64
        )
        value = float(event["external"]["threshold"]) if fits else None
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        raise NotCleared(f"No release of model {model} for the field can be read from {record}: {error!r}") from error
    if value is None or not 0 < value <= 1:
        raise NotCleared(f"The registry has not released model {model} for photographs from the field.")
    return value
