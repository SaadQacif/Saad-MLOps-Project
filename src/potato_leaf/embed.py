"""Run every photograph through the network once and store the embeddings."""

from concurrent.futures import ThreadPoolExecutor
from itertools import batched

import numpy as np
from PIL import Image

from .backbone import Embedder
from .config import EMBEDDINGS
from .data import field_photos, load_manifest
from .images import preprocess
from .versions import versions


def prepare(pair):
    index, row = pair
    return {name: preprocess(image) for name, image in versions(row, index).items()}


def main(batch_size=32):
    network = Embedder()
    manifest = load_manifest()
    parts = {}
    with ThreadPoolExecutor() as pool:
        for rows in batched(enumerate(manifest.itertuples()), batch_size):
            ready = list(pool.map(prepare, rows))
            for name in ready[0]:
                parts.setdefault(name, []).append(network(np.stack([r[name] for r in ready])))
        paths, field_labels = field_photos()
        for chunk in batched(paths, batch_size):
            ready = list(pool.map(lambda path: preprocess(Image.open(path)), chunk))
            parts.setdefault("field", []).append(network(np.stack(ready)))
    arrays = {name: np.concatenate(blocks) for name, blocks in parts.items()}
    np.savez(EMBEDDINGS, field_labels=field_labels, **arrays)
    print({name: block.shape for name, block in arrays.items()})


if __name__ == "__main__":
    main()
