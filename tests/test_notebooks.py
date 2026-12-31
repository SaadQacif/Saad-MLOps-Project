"""Every notebook runs from top to bottom on the results of the pipeline."""

import nbformat
import pytest
from nbclient import NotebookClient

from potato_leaf.config import EMBEDDINGS, PLANTVILLAGE, ROOT

pytestmark = [
    pytest.mark.artifacts,
    pytest.mark.skipif(not (PLANTVILLAGE.exists() and EMBEDDINGS.exists()), reason="run `dvc repro` first"),
]


@pytest.mark.parametrize("path", sorted((ROOT / "notebooks").glob("0*.ipynb")), ids=lambda p: p.stem)
def test_notebook_runs(path):
    notebook = nbformat.read(path, as_version=4)
    saved = [o for cell in notebook.cells if cell.cell_type == "code" for o in cell.outputs]
    assert saved, "The notebook was saved without its outputs."
    assert not [o for o in saved if o.output_type == "error"]
    NotebookClient(notebook, timeout=600, resources={"metadata": {"path": str(path.parent)}}).execute()
