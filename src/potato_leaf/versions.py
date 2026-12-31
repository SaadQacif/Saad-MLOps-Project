"""The versions of each photograph used for training and for testing, always drawn from the same seeds."""

import numpy as np
from PIL import Image

from .data import photo_path
from .images import SHIFTS, swap_background, vary_camera

# Backgrounds used for testing are drawn from another stream than the ones used for training.
SWAP_SEEDS = {"swapped": 1, "swapped_test": 2}


def versions(row, index):
    """All versions of the photograph in one row of the manifest."""
    with Image.open(photo_path(row, "color")) as c, Image.open(photo_path(row, "segmented")) as s:
        color, segmented = c.convert("RGB"), s.convert("RGB")
    images = {"color": color, "segmented": segmented}
    for name, seed in SWAP_SEEDS.items():
        images[name] = swap_background(color, segmented, np.random.default_rng([seed, index]))
    rng = np.random.default_rng([3, index])
    images["camera"] = vary_camera(images["swapped"] if rng.random() < 0.5 else color, rng)
    return images | {name: shift(color) for name, shift in SHIFTS.items()}
