"""Export the pretrained image network to ONNX, so that training and serving run the same file."""

import hashlib
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from .config import BACKBONE, load_params


def drop_notes(path):
    """Remove the exporter's notes, which name local files, so that every machine writes the same bytes."""
    import onnx

    model = onnx.load(path)
    graph = model.graph
    for part in (model, graph, *graph.node, *graph.value_info, *graph.input, *graph.output, *graph.initializer):
        part.ClearField("metadata_props")
    Path(path).write_bytes(model.SerializeToString(deterministic=True))


def export(params, target=BACKBONE):
    import timm
    import torch

    with urllib.request.urlopen(params["weights"]) as response:
        weights = response.read()
    if hashlib.sha256(weights).hexdigest() != params["sha256"]:
        raise RuntimeError("The pretrained weights do not match the checksum in params.yaml.")

    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "weights.pth"
        file.write_bytes(weights)
        # The file predates torch's safe format. Its checksum is fixed in params.yaml.
        state = torch.load(file, map_location="cpu", weights_only=False)
    model = timm.create_model(params["name"], pretrained=False)
    model.load_state_dict(state)
    model.reset_classifier(0)
    model.eval()

    target.parent.mkdir(parents=True, exist_ok=True)
    example = torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(0))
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
    difference = np.abs(Embedder(target)(example.numpy()) - expected).max()
    if difference > 1e-3:
        raise RuntimeError(f"The ONNX file differs from the torch model by {difference:.2g}.")
    return difference


class Embedder:
    """Runs the ONNX network on arrays made by `images.preprocess`."""

    def __init__(self, path=BACKBONE, threads=0):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def __call__(self, batch):
        return self.session.run(None, {"image": np.asarray(batch, dtype=np.float32)})[0]


if __name__ == "__main__":
    print(f"Exported {BACKBONE.name}; largest difference from torch: {export(load_params()['backbone']):.1e}")
