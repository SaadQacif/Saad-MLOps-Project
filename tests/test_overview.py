"""The animated figure of the README shows the stored results."""

import re
import xml.etree.ElementTree as ElementTree

import pytest

from potato_leaf import overview
from potato_leaf.config import ROOT

NUMBER = r"-?\d+(?:\.\d+)?"
FILES = [(layout, theme) for layout in overview.LAYOUTS for theme in overview.THEMES]


@pytest.fixture(scope="module")
def values():
    return overview.measured()


@pytest.mark.parametrize(("layout", "theme"), FILES)
def test_the_file_is_drawn_from_the_results(values, layout, theme):
    """Same drawing, with positions that differ by less than a visible amount when the results are computed again."""
    stored = (overview.OUT / f"{layout}-{theme}.svg").read_text(encoding="utf-8")
    drawn = overview.figure(values, layout, theme)
    assert re.sub(NUMBER, "0", stored) == re.sub(NUMBER, "0", drawn)
    pairs = zip(re.findall(NUMBER, stored), re.findall(NUMBER, drawn), strict=True)
    assert all(abs(float(a) - float(b)) <= 0.25 for a, b in pairs)


@pytest.mark.parametrize(("layout", "theme"), FILES)
def test_without_animation_the_figure_is_complete(values, layout, theme):
    """The attributes hold the final state: all numbers can be read, and only the moving copies are hidden."""
    root = ElementTree.fromstring(overview.figure(values, layout, theme))
    parents = {child: parent for parent in root.iter() for child in parent}

    def visible(element):
        while element is not None:
            if element.get("opacity") == "0":
                return False
            element = parents.get(element)
        return True

    shown = [e.text for e in root.iter("{http://www.w3.org/2000/svg}text") if visible(e) and e.get("class") == "n"]
    served = [f"{100 * entry['value'] + 1e-9:.1f}" for entry in values["methods"][overview.SERVED]]
    medians = [values["changes"][stream]["median"] for stream in overview.STREAMS]
    rule = values["simulation"]
    index = rule["loss_of_healthy_recall"].index(0.2)
    released = [f"{100 * rule[k][index]:.0f}" for k in ("released_despite_loss_plain", "released_despite_loss")]
    assert shown == [*served, *released, *(f"{m:.0f}" for m in medians if m)]
    assert not any(m for m in medians[-1:])  # the text beside the last stream says that no alarm is raised


def test_the_figure_needs_no_other_file():
    """An image element loads no scripts, fonts or pictures from another address."""
    for file in overview.OUT.iterdir():
        text = file.read_text(encoding="utf-8")
        assert not re.search(r"<script|<image|@import|url\(|href", text), file.name
        assert "prefers-reduced-motion" in text


def test_the_readme_quotes_the_figure(values):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for layout, theme in FILES:
        assert f'"docs/overview/{layout}-{theme}.svg"' in readme
    assert sorted(f.name for f in overview.OUT.iterdir()) == sorted(f"{a}-{b}.svg" for a, b in FILES)
    lab, *field = (f"{100 * entry['value'] + 1e-9:.1f}%" for entry in values["methods"][overview.SERVED])
    assert f"the {len(values['methods'])} evaluated methods" in readme
    assert f"decreases from {lab} to {' and '.join(field)}" in readme
    rule = values["simulation"]
    plain, proposed = (
        f"{100 * rule[k][rule['loss_of_healthy_recall'].index(0.2)]:.0f}%"
        for k in ("released_despite_loss_plain", "released_despite_loss")
    )
    assert f"is {plain} for a decision by the mean accuracy and {proposed} for the proposed procedure" in readme
