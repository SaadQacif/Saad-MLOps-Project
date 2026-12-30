"""Run every photograph through the network once and store the embeddings."""

from concurrent.futures import ThreadPoolExecutor
from itertools import batched

import numpy as np
from PIL import Image

from .backbone import Embedder
from .config import EMBEDDINGS
from .data import field_photos, load_manifest, photo_path
from .images import SHIFTS, preprocess, swap_background, vary_camera

# Backgrounds used for testing are drawn from another stream than the ones used for training.
SWAP_SEEDS = {"swapped": 1, "swapped_test": 2}


def versions(row, index):
    """All versions of one photograph, ready for the network."""
    with Image.open(photo_path(row, "color")) as c, Image.open(photo_path(row, "segmented")) as s:
        color, segmented = c.convert("RGB"), s.convert("RGB")
    images = {"color": color, "segmented": segmented}
    for name, seed in SWAP_SEEDS.items():
        images[name] = swap_background(color, segmented, np.random.default_rng([seed, index]))
    rng = np.random.default_rng([3, index])
    images["camera"] = vary_camera(images["swapped"] if rng.random() < 0.5 else color, rng)
    images |= {name: shift(color) for name, shift in SHIFTS.items()}
    return {name: preprocess(image) for name, image in images.items()}


def main(batch_size=32):
    network = Embedder()
    manifest = load_manifest()
    parts = {}
    with ThreadPoolExecutor() as pool:
        for rows in batched(enumerate(manifest.itertuples()), batch_size):
            ready = list(pool.map(lambda pair: versions(pair[1], pair[0]), rows))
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
