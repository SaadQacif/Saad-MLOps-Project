import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from PIL import Image

from potato_leaf.features import border_pixels
from potato_leaf.images import MEAN, STD, centre, preprocess, swap_background, vary_camera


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


@pytest.mark.parametrize("size", [(256, 256), (901, 611), (300, 224), (1200, 1999), (223, 640), (97, 90)])
def test_only_the_centre_is_resized_and_gives_the_same_picture(leaf, size):
    """The direct way agrees with resizing the whole photograph and cutting out the centre."""
    photo = leaf[0].resize(size)
    whole = photo.resize([max(224, round(side * 224 / min(size))) for side in size], Image.Resampling.BICUBIC)
    left, top = ((side - 224) // 2 for side in whole.size)
    expected = np.asarray(whole.crop((left, top, left + 224, top + 224)), dtype=np.float32)
    found = (preprocess(photo).transpose(1, 2, 0) * STD + MEAN) * 255
    assert np.abs(found - expected).max() < 1.01  # one level of 255, from the rounding of the box


@given(st.integers(1, 100_000), st.integers(1, 100_000))
def test_the_centre_lies_inside_every_photograph(width, height):
    left, top, right, bottom = centre(width, height)
    assert 0 <= left < right <= width
    assert 0 <= top < bottom <= height
    assert max(right - left, bottom - top) <= 1.003 * min(width, height)  # 224.5 / 224 from rounding the size


@pytest.mark.parametrize("size", [(1, 10_000), (10_000, 1), (3, 2_000_000)])
def test_no_image_on_the_way_is_larger_than_the_photograph(size, monkeypatch):
    made, resize = [], Image.Image.resize

    def watched(image, *arguments, **options):
        result = resize(image, *arguments, **options)
        made.append(result.size)
        return result

    monkeypatch.setattr(Image.Image, "resize", watched)
    assert preprocess(Image.new("RGB", size)).shape == (3, 224, 224)
    assert made == [(224, 224)]


def test_preprocess_applies_the_camera_rotation(leaf):
    photo = leaf[0]
    turned = photo.transpose(Image.Transpose.ROTATE_90)
    turned.getexif()[274] = 6  # "rotate 90 degrees clockwise to display"
    difference = (preprocess(turned) - preprocess(photo)).transpose(1, 2, 0) * STD * 255
    assert np.abs(difference).max() < 1.01  # the rows and columns are rounded in another order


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


def test_border_pixels_ignore_the_leaf(leaf):
    pixels = np.asarray(leaf[0]).copy()
    before = border_pixels(Image.fromarray(pixels))
    pixels[leaf[1]] = 0
    np.testing.assert_array_equal(before, border_pixels(Image.fromarray(pixels)))
    assert before.shape == (24,)
