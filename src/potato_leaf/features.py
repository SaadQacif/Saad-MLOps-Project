"""Thirty measured descriptors of a leaf, the interpretable baseline.

They are computed on the photograph with its background removed: twelve colour moments, four colour
proportions, six texture values and eight shape values.
"""

import numpy as np
from scipy import ndimage, stats
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import regionprops

CHANNELS = ("red", "green", "blue")
NAMES = (
    *(f"{c}_{m}" for c in CHANNELS for m in ("mean", "std", "skew", "kurtosis")),
    "green_share",
    "brown_share",
    "yellow_share",
    "dark_share",
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
    "entropy",
    "area",
    "perimeter",
    "circularity",
    "eccentricity",
    "solidity",
    "aspect_ratio",
    "extent",
    "holes",
)


def describe(image):
    pixels = np.asarray(image.convert("RGB"))
    leaf = ndimage.binary_opening(pixels.max(axis=2) > 12, iterations=1)
    parts, count = ndimage.label(leaf)
    if count == 0:
        return np.zeros(len(NAMES))
    leaf = parts == 1 + np.argmax(ndimage.sum_labels(leaf, parts, range(1, count + 1)))
    inside = pixels[leaf].astype(float)
    moments = np.stack([inside.mean(0), inside.std(0), stats.skew(inside), stats.kurtosis(inside)], axis=1)

    hue, saturation, value = rgb2hsv(pixels)[leaf].T
    colored = saturation > 0.15
    shares = [
        np.mean(colored & (hue > 0.2) & (hue < 0.45)),
        np.mean(colored & (hue < 0.11) & (value < 0.7)),
        np.mean(colored & (hue >= 0.11) & (hue <= 0.2)),
        np.mean(value < 0.25),
    ]

    gray = np.where(leaf, 1 + np.floor(rgb2gray(pixels) * 30.999), 0).astype(np.uint8)
    pairs = graycomatrix(gray, [1, 2], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True)
    pairs = pairs[1:, 1:].astype(float)
    pairs /= pairs.sum(axis=(0, 1), keepdims=True)
    texture = [
        graycoprops(pairs, name).mean()
        for name in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")
    ]
    texture.append(stats.entropy(np.bincount(gray[leaf]) / leaf.sum()))

    region = regionprops(leaf.astype(np.uint8))[0]
    shape = [
        region.area / leaf.size,
        region.perimeter / leaf.shape[0],
        4 * np.pi * region.area / max(region.perimeter, 1) ** 2,
        region.eccentricity,
        region.solidity,
        region.axis_minor_length / max(region.axis_major_length, 1),
        region.extent,
        1 - region.area / region.area_filled,
    ]
    return np.array([*moments.ravel(), *shares, *texture, *shape])


def border_pixels(image):
    """Colours of eight pixels on the border of the photograph: the corners and the side centres."""
    pixels = np.asarray(image.convert("RGB"))
    rows, columns = ([0, size // 2, size - 1] for size in pixels.shape[:2])
    return np.concatenate([pixels[r, c] for i, r in enumerate(rows) for j, c in enumerate(columns) if (i, j) != (1, 1)])
