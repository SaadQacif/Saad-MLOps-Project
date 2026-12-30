import numpy as np
from PIL import Image

from potato_leaf.features import NAMES, border_pixels, describe
from potato_leaf.images import MEAN, STD, preprocess, swap_background, vary_camera


def test_preprocess_gives_the_network_input(leaf):
    x = preprocess(leaf[0])
    assert x.shape == (3, 224, 224)
    assert x.dtype == np.float32
    white = preprocess(Image.new("RGB", (300, 500), "white"))
    np.testing.assert_allclose(white[:, 0, 0], (1 - MEAN) / STD, rtol=1e-5)


def test_preprocess_accepts_any_photograph(leaf):
    for image in (
        leaf[0].convert("L"),
        leaf[0].convert("RGBA"),
        leaf[0].resize((40, 1200)),
        leaf[0].convert("P"),
    ):
        assert preprocess(image).shape == (3, 224, 224)


def test_preprocess_applies_the_camera_rotation(leaf):
    photo = leaf[0]
    turned = photo.transpose(Image.Transpose.ROTATE_90)
    turned.getexif()[274] = 6  # "rotate 90 degrees clockwise to display"
    np.testing.assert_allclose(preprocess(turned), preprocess(photo), atol=1e-5)


def test_swapped_background_changes_only_the_background(leaf):
    photo, inside = leaf
    segmented = np.asarray(photo).copy()
    segmented[~inside] = 0
    swapped = np.asarray(swap_background(photo, Image.fromarray(segmented), np.random.default_rng(3)))
    np.testing.assert_array_equal(swapped[inside], np.asarray(photo)[inside])
    assert np.abs(swapped[~inside].astype(int) - np.asarray(photo)[~inside]).mean() > 10
    again = np.asarray(swap_background(photo, Image.fromarray(segmented), np.random.default_rng(3)))
    np.testing.assert_array_equal(swapped, again)


def test_camera_changes_are_repeatable_and_keep_the_size(leaf):
    first, second = (vary_camera(leaf[0], np.random.default_rng(seed)) for seed in (5, 5))
    np.testing.assert_array_equal(np.asarray(first), np.asarray(second))
    assert first.size == leaf[0].size
    assert np.asarray(vary_camera(leaf[0], np.random.default_rng(6))).std() != np.asarray(first).std()


def test_descriptors_measure_the_leaf(leaf):
    photo, inside = leaf
    segmented = np.asarray(photo).copy()
    segmented[~inside] = 0
    values = dict(zip(NAMES, describe(Image.fromarray(segmented)), strict=True))
    assert len(values) == 30
    assert np.isfinite(list(values.values())).all()
    assert abs(values["area"] - inside.mean()) < 0.01
    assert abs(values["aspect_ratio"] - 80 / 110) < 0.02
    assert values["green_mean"] > values["red_mean"] > values["blue_mean"]
    assert 0.02 < values["brown_share"] < 0.1


def test_every_descriptor_varies(leaf):
    rng = np.random.default_rng(0)
    photos = []
    for _ in range(6):
        pixels = np.zeros((128, 128, 3), dtype=np.uint8)
        y, x = np.mgrid[:128, :128]
        inside = ((x - 64) / rng.uniform(20, 55)) ** 2 + ((y - 64) / rng.uniform(20, 55)) ** 2 < 1
        inside &= (x - 64) ** 2 + (y - 64) ** 2 > rng.uniform(4, 60)
        pixels[inside] = rng.integers(20, 255, 3) * rng.uniform(0.3, 1, (inside.sum(), 1))
        photos.append(describe(Image.fromarray(pixels)))
    varying = np.std(photos, axis=0) > 0
    assert varying[[i for i, n in enumerate(NAMES) if not n.endswith("_share")]].all()


def test_border_pixels_ignore_the_leaf(leaf):
    pixels = np.asarray(leaf[0]).copy()
    before = border_pixels(Image.fromarray(pixels))
    pixels[leaf[1]] = 0
    np.testing.assert_array_equal(before, border_pixels(Image.fromarray(pixels)))
    assert before.shape == (24,)
