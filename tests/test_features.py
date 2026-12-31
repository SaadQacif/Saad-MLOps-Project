"""The measured descriptors on drawn leaves, where the right values are known."""

import numpy as np
import pytest
from PIL import Image, ImageEnhance
from skimage.color import rgb2lab

from potato_leaf.config import ROOT
from potato_leaf.feature_study import reliability
from potato_leaf.features import DESCRIPTORS, FAMILIES, NAMES, attempt, cut_out, describe, given_leaf

COLOURS = ("lesion_darkness", "lesion_browning", "edge_yellowness")  # differences of colour, which scale with the light


def named(values):
    return dict(zip(NAMES, values, strict=True))


def draw(spots=((100, 90, 11), (150, 150, 11), (120, 190, 11)), halo=False, stem=False, seed=0):
    """A green ellipse on a violet-grey sheet, with round brown spots given by centre and radius."""
    y, x = np.mgrid[:256, :256]
    pixels = np.full((256, 256, 3), (150.0, 140.0, 155.0))
    inside = ((x - 128) / 80) ** 2 + ((y - 128) / 100) ** 2 < 1
    if stem:
        inside |= (np.abs(x - 128) < 4) & (y >= 128) & (y < 250)
    pixels[inside] = (70, 130, 50)
    for cx, cy, radius in spots:
        distance = np.hypot(x - cx, y - cy)
        if halo:
            pixels[(distance < radius + 4) & inside] = (190, 190, 60)
        pixels[(distance < radius) & inside] = (95, 65, 45)
    pixels += np.random.default_rng(seed).normal(0, 4, pixels.shape)
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8)), inside


def test_the_leaf_is_found_on_a_plain_sheet():
    photo, inside = draw()
    found = cut_out(rgb2lab(np.asarray(photo)))
    assert (found & inside).sum() / (found | inside).sum() > 0.97


def test_lesions_have_the_drawn_number_size_and_colour():
    values = named(describe(draw()[0]))
    area = np.pi * 80 * 100
    assert values["lesion_count"] == pytest.approx(np.log(4))
    assert values["lesion_share"] == pytest.approx(3 * np.pi * 11**2 / area, rel=0.1)
    assert values["lesion_largest"] == pytest.approx(np.pi * 11**2 / area, rel=0.1)
    assert values["lesion_evenness"] > 0.99
    assert values["lesion_darkness"] > 10
    assert values["lesion_browning"] > 20
    clean = named(describe(draw(spots=())[0]))
    assert all(clean[name] == 0 for name in DESCRIPTORS["lesions"])


def test_place_and_halo_of_a_lesion():
    middle = named(describe(draw(spots=((128, 128, 14),))[0]))
    edge = named(describe(draw(spots=((60, 128, 14),))[0]))
    assert middle["lesion_at_margin"] == 0 < edge["lesion_at_margin"]
    halo = named(describe(draw(halo=True)[0]))
    assert halo["edge_yellowness"] > 5 + named(describe(draw()[0]))["edge_yellowness"]


def test_shape():
    values = named(describe(draw(spots=())[0]))
    assert values["solidity"] == pytest.approx(1, abs=0.03)
    assert values["circularity"] == pytest.approx(0.98, abs=0.08)
    with_stem = named(describe(draw(spots=(), stem=True)[0]))
    assert with_stem["solidity"] == pytest.approx(values["solidity"], abs=0.02)


@pytest.mark.parametrize(
    "turn", [Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.FLIP_LEFT_RIGHT]
)
def test_turning_the_photograph_changes_nothing(turn):
    photo = draw()[0]
    np.testing.assert_allclose(describe(photo.transpose(turn)), describe(photo), rtol=1e-6, atol=1e-6)


def test_light_changes_the_colour_and_hardly_anything_else():
    photo = draw()[0]
    before, after = describe(photo), describe(ImageEnhance.Brightness(photo).enhance(0.7))
    for family in ("lesions", "shape"):
        columns = [i for i in FAMILIES[family] if NAMES[i] not in COLOURS]
        np.testing.assert_allclose(after[columns], before[columns], atol=0.06, err_msg=family)
    assert abs(after[NAMES.index("contrast")] / before[NAMES.index("contrast")] - 1) < 0.1
    assert after[NAMES.index("lightness_mean")] < before[NAMES.index("lightness_mean")] - 5


def test_the_authors_cut_out_gives_nearly_the_same_values():
    photo, inside = draw()
    pixels = np.asarray(photo).copy()
    pixels[~inside] = 0
    given, found = describe(photo, given_leaf(Image.fromarray(pixels))), describe(photo)
    assert abs(named(given)["lesion_share"] - named(found)["lesion_share"]) < 0.005
    assert abs(named(given)["red_green_mean"] - named(found)["red_green_mean"]) < 1


def test_a_photograph_without_a_leaf():
    empty = Image.new("RGB", (256, 256), (150, 140, 155))
    with pytest.raises(ValueError, match="No leaf"):
        describe(empty)
    assert not attempt(empty).any()


def test_reliability_recovers_a_known_share_of_variance():
    rng = np.random.default_rng(0)
    leaves, labels = np.repeat(np.arange(3000), 4), np.repeat(np.arange(3), 4000)
    between, within = rng.normal(size=3000)[leaves], rng.normal(size=12000)
    values = np.stack([between * 2 + within, within, between], axis=1) + 5 * labels[:, None]
    np.testing.assert_allclose(reliability(values, labels, leaves), [0.8, 0, 1], atol=0.02)


def test_every_definition_is_in_the_documentation():
    page = (ROOT / "docs/features.md").read_text(encoding="utf-8")
    for names in DESCRIPTORS.values():
        for name, meaning in names.items():
            if name.startswith("pattern_") and name != "pattern_0":
                continue
            assert f"| `{name}` | {meaning}" in page, name
