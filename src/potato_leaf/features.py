"""Measured descriptors of a potato leaf, with a definition for each.

They describe what a plant pathologist looks at: the colour of the tissue, the number, size, place
and halo of the lesions, the texture of the surface and the outline of the blade. `cut_out` finds the
leaf on a plain sheet, so the descriptors need nothing but the photograph. docs/features.md explains
the choices.

    python -m potato_leaf.features     measure every photograph and write artifacts/features.npz
"""

import numpy as np
from PIL import Image
from scipy import ndimage, stats
from skimage.color import rgb2lab
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.filters import threshold_otsu
from skimage.measure import perimeter_crofton
from skimage.morphology import convex_hull_image

GREY_LEVELS = 32
HUE_SHIFT = 16.0  # degrees between healthy tissue and a lesion on the colour wheel of CIELAB
FAINT = 0.35  # a pixel with less than this share of the leaf's usual colourfulness counts as a lesion
SMALLEST = 0.0005  # share of the blade below which a spot is noise

DESCRIPTORS = {
    "colour": {
        "lightness_mean": "mean lightness L* of the blade",
        "lightness_std": "standard deviation of L*",
        "lightness_skew": "skewness of L*",
        "red_green_mean": "mean of a*, negative for green",
        "red_green_std": "standard deviation of a*",
        "red_green_skew": "skewness of a*",
        "yellow_blue_mean": "mean of b*, positive for yellow",
        "yellow_blue_std": "standard deviation of b*",
        "yellow_blue_skew": "skewness of b*",
    },
    "lesions": {
        "lesion_share": "area of all lesions divided by the area of the blade",
        "lesion_count": "number of lesions, as log(1 + n)",
        "lesion_largest": "area of the largest lesion divided by the area of the blade",
        "lesion_evenness": "entropy of the shares of the lesions divided by log(n), 0 for fewer than two",
        "lesion_at_margin": "share of the lesion area in the outer tenth of the blade",
        "lesion_spread": "distance of lesion pixels from their common centre, in units of the blade's size",
        "lesion_darkness": "mean L* of healthy tissue minus mean L* of the lesions",
        "lesion_browning": "mean a* of the lesions minus mean a* of healthy tissue",
        "edge_yellowness": "mean b* of a narrow band along the edge of the lesions minus mean b* of healthy tissue",
    },
    "texture": {
        "contrast": "mean squared difference of the grey ranks of neighbouring pixels",
        "homogeneity": "mean of 1 / (1 + squared difference)",
        "energy": "root of the summed squares of the pair frequencies",
        "correlation": "correlation of the grey ranks of neighbouring pixels",
        "contrast_growth": "contrast at a distance of four pixels divided by contrast at one",
        **{f"pattern_{i}": f"share of local binary patterns of rotation class {i}" for i in range(10)},
    },
    "shape": {
        "solidity": "area divided by the area of the convex hull",
        "circularity": "4 pi area / perimeter squared",
        "margin_roughness": "perimeter divided by the perimeter of the convex hull",
    },
}
NAMES = tuple(name for family in DESCRIPTORS.values() for name in family)
FAMILIES = {family: [NAMES.index(n) for n in names] for family, names in DESCRIPTORS.items()}


def largest(mask):
    parts, count = ndimage.label(mask)
    if count == 0:
        return mask
    return parts == 1 + np.argmax(ndimage.sum_labels(mask, parts, range(1, count + 1)))


def cut_out(lab):
    """The leaf on a plain sheet, found by its distance from the sheet in colour and not in lightness.

    Shadows change the lightness of the sheet and hardly its colour. The colour of the sheet is the median
    along the border of the photograph. The threshold is 0.6 of Otsu's, because pale lesions lie between the
    sheet and the green tissue, and lesions inside the outline are recovered by filling it.
    """
    size = lab.shape[:2]
    border = np.ones(size, dtype=bool)
    width = max(2, min(size) // 40)
    border[width:-width, width:-width] = False
    sheet = np.median(lab[border], axis=0)
    distance = ndimage.gaussian_filter(np.hypot(lab[..., 1] - sheet[1], lab[..., 2] - sheet[2]), 1)
    leaf = distance > max(6.0, 0.6 * threshold_otsu(distance))
    return largest(ndimage.binary_fill_holes(ndimage.binary_opening(leaf, iterations=2)))


def blade(leaf):
    """The leaf without its stem: the largest part that a small disk can cover."""
    radius = max(1, round(0.03 * np.sqrt(leaf.sum())))
    padded = np.pad(leaf, radius)
    # opening with a disk, through distances, which is faster than with the disk itself
    core = ndimage.distance_transform_edt(padded) > radius
    core = ndimage.distance_transform_edt(~core) <= radius
    core = largest(core[radius:-radius, radius:-radius])
    return core if core.any() else leaf


def lesions(lab, leaf):
    """Tissue whose hue has left the green of this leaf, or that has lost its colour.

    Both limits are relative to the leaf itself, so they do not depend on the light of the photograph.
    The outermost two pixels are left out, because they mix the leaf with the sheet.
    """
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    colourfulness = np.hypot(lab[..., 1], lab[..., 2])
    green, usual = np.percentile(hue[leaf], 80), np.median(colourfulness[leaf])
    sick = ndimage.binary_erosion(leaf, iterations=2) & ((hue < green - HUE_SHIFT) | (colourfulness < FAINT * usual))
    sick = ndimage.binary_opening(sick)
    parts, count = ndimage.label(sick, np.ones((3, 3)))
    if count:
        areas = ndimage.sum_labels(sick, parts, range(1, count + 1))
        sick &= np.isin(parts, 1 + np.flatnonzero(areas >= SMALLEST * leaf.sum()))
    return sick


def lesion_values(lab, leaf, sick):
    area, healthy = leaf.sum(), leaf & ~sick
    parts, count = ndimage.label(sick, np.ones((3, 3)))
    if count == 0 or not healthy.any():
        return [float(count > 0), 0, float(count > 0), 0, 0, 0, 0, 0, 0]
    areas = ndimage.sum_labels(sick, parts, range(1, count + 1))
    depth = ndimage.distance_transform_edt(leaf)
    rows, columns = np.nonzero(sick)
    spread = np.hypot(rows - rows.mean(), columns - columns.mean()).mean() / np.sqrt(area)
    width = max(1, round(0.01 * np.sqrt(area)))
    edge = ndimage.binary_dilation(sick, iterations=width) & ~ndimage.binary_erosion(sick, iterations=width) & leaf
    usual = lab[healthy].mean(axis=0)
    inside = lab[sick].mean(axis=0)
    return [
        areas.sum() / area,
        np.log1p(count),
        areas.max() / area,
        stats.entropy(areas) / np.log(count) if count > 1 else 0.0,
        np.mean(depth[sick] < np.quantile(depth[leaf], 0.1)),
        spread,
        usual[0] - inside[0],
        inside[1] - usual[1],
        lab[edge][:, 2].mean() - usual[2],
    ]


def texture_values(lightness, leaf):
    """Haralick's values and local binary patterns on grey ranks.

    The grey levels are ranks within the leaf, 32 groups of equal size. A brighter or darker photograph
    of the same leaf therefore gives the same values.
    """
    limits = np.quantile(lightness[leaf], np.linspace(0, 1, GREY_LEVELS + 1)[1:-1])
    ranks = np.where(leaf, 1 + np.searchsorted(limits, lightness, side="right"), 0).astype(np.uint8)
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    pairs = graycomatrix(ranks, [1, 4], angles, levels=GREY_LEVELS + 1, symmetric=True)[1:, 1:].astype(float)
    pairs /= np.maximum(pairs.sum(axis=(0, 1), keepdims=True), 1)
    contrast = graycoprops(pairs, "contrast").mean(axis=1)
    near = pairs[:, :, :1]
    values = [contrast[0]] + [graycoprops(near, n).mean() for n in ("homogeneity", "energy", "correlation")]
    inner = ndimage.binary_erosion(leaf, iterations=2)
    codes = local_binary_pattern(np.round(2.55 * lightness).astype(np.uint8), 8, 1, "uniform")[
        inner if inner.any() else leaf
    ]
    return [*values, contrast[1] / max(contrast[0], 1e-9), *np.bincount(codes.astype(int), minlength=10) / len(codes)]


def shape_values(leaf):
    filled = ndimage.binary_fill_holes(leaf)
    hull = convex_hull_image(filled)
    outline = perimeter_crofton(filled)
    return [
        filled.sum() / hull.sum(),
        4 * np.pi * filled.sum() / max(outline, 1) ** 2,
        outline / max(perimeter_crofton(hull), 1),
    ]


def moments(values):
    """Mean, standard deviation and skewness of each column."""
    mean, spread = values.mean(axis=0), values.std(axis=0)
    centred = values - mean
    skew = (centred * centred * centred).mean(axis=0) / np.maximum(spread, 1e-9) ** 3
    return np.stack([mean, spread, skew], axis=1).ravel()


def describe(image, leaf=None):
    """All descriptors of one photograph, in the order of NAMES. `leaf` marks the leaf where it is known."""
    lab = rgb2lab(np.asarray(image.convert("RGB")))
    leaf = cut_out(lab) if leaf is None else largest(leaf)
    if leaf.sum() < 100:
        raise ValueError("No leaf was found on a plain background.")
    rows, columns = (slice(max(0, i.min() - 2), i.max() + 3) for i in np.nonzero(leaf))
    lab, leaf = lab[rows, columns], blade(leaf[rows, columns])
    return np.array(
        [
            *moments(lab[leaf]),
            *lesion_values(lab, leaf, lesions(lab, leaf)),
            *texture_values(lab[..., 0], leaf),
            *shape_values(leaf),
        ]
    )


def given_leaf(segmented):
    """The leaf as the authors of the data set cut it out, on black."""
    return ndimage.binary_opening(np.asarray(segmented.convert("RGB")).max(axis=2) > 12)


def gradients(image):
    """Histogram of oriented gradients on a grid of 8 by 8 cells, a common general-purpose descriptor."""
    grey = np.asarray(image.convert("L").resize((128, 128), Image.Resampling.BICUBIC))
    return hog(grey, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))


def border_pixels(image):
    """Colours of eight pixels on the border of the photograph: the corners and the side centres."""
    pixels = np.asarray(image.convert("RGB"))
    rows, columns = ([0, size // 2, size - 1] for size in pixels.shape[:2])
    return np.concatenate([pixels[r, c] for i, r in enumerate(rows) for j, c in enumerate(columns) if (i, j) != (1, 1)])


def attempt(image, leaf=None):
    """Descriptors, or zeros for a photograph on which no leaf is found."""
    try:
        return describe(image, leaf)
    except ValueError:
        return np.zeros(len(NAMES))


def measure(job):
    """Descriptors of every version of one photograph that the evaluation needs, and its border pixels."""
    from .versions import versions

    index, row = job
    images = versions(row, index)
    values = {name: attempt(images[name]) for name in ("color", "camera", "swapped_test", "darker", "blurred")}
    values["rotated"] = values["color"]  # a quarter turn changes nothing; tests/test_features.py checks it
    values["given"] = attempt(images["segmented"], given_leaf(images["segmented"]))
    return values | {"border": border_pixels(images["color"]), "gradients": gradients(images["segmented"])}


def main():
    from joblib import Parallel, delayed

    from .config import FEATURES
    from .data import load_manifest

    rows = Parallel(n_jobs=-1, batch_size=16)(delayed(measure)(job) for job in enumerate(load_manifest().itertuples()))
    arrays = {name: np.stack([r[name] for r in rows]).astype(np.float32) for name in rows[0]}
    FEATURES.parent.mkdir(parents=True, exist_ok=True)
    np.savez(FEATURES, names=np.array(NAMES), **arrays)
    missed = {n: int((a == 0).all(axis=1).sum()) for n, a in arrays.items()}
    print(f"Measured {len(NAMES)} descriptors on {len(rows)} photographs. No leaf found: {missed}")


if __name__ == "__main__":
    main()
