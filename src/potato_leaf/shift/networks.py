"""The frozen networks of the study, exported to ONNX like the served one, and their features."""

import hashlib
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np

from ..backbone import Embedder, drop_notes
from ..images import SIZE


def load(params):
    """The pretrained network as a torch module that returns features. Its weights must match their checksum."""
    import timm
    import torch
    from timm.models.vision_transformer import VisionTransformer, checkpoint_filter_fn

    with urllib.request.urlopen(params["weights"]) as response:
        content = response.read()
    found = hashlib.sha256(content).hexdigest()
    if found != params["sha256"]:
        raise RuntimeError(f"The weights of {params['name']} have the checksum {found}, not the one in params.yaml.")
    with tempfile.NamedTemporaryFile(suffix=".pth") as file:
        file.write(content)
        file.flush()
        # Files from before torch's safe format can only be read without it. Their checksum was compared above.
        state = torch.load(file.name, map_location="cpu", weights_only=not params.get("legacy", False))
    model = timm.create_model(params["name"], pretrained=False, **params.get("options", {}))
    if isinstance(model, VisionTransformer):
        state = checkpoint_filter_fn(state, model)  # brings the position embedding to the size of the input
    model.load_state_dict(state)
    model.reset_classifier(0)
    return model.eval()


def export(params, target):
    """Write the network as an ONNX file and return its largest difference from the torch module."""
    import torch

    model, target = load(params), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    example = torch.randn(2, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(0))
    torch.onnx.export(
        model,
        (example,),
        target,
        input_names=["image"],
        output_names=["embedding"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=1024)},),
        dynamo=True,
        external_data=False,
        verbose=False,
    )
    drop_notes(target)
    with torch.inference_mode():
        expected = model(example).numpy()
    difference = float(np.abs(Embedder(target)(example.numpy()) - expected).max())
    if difference > 1e-2 * float(np.abs(expected).max()):
        raise RuntimeError(f"The ONNX file differs from the torch model by {difference:.2g}.")
    return difference


def features(network, items, prepare, batch=32):
    """Features of every item, where `prepare` turns an item into one input array or a dict of named ones."""
    parts = {}
    with ThreadPoolExecutor() as pool:
        for chunk in batched(items, batch):
            ready = list(pool.map(prepare, chunk))
            if not isinstance(ready[0], dict):
                ready = [{"": array} for array in ready]
            for name in ready[0]:
                parts.setdefault(name, []).append(network(np.stack([r[name] for r in ready])))
    arrays = {name: np.concatenate(blocks) for name, blocks in parts.items()}
    return arrays[""] if list(arrays) == [""] else arrays
