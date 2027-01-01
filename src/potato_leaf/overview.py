"""Draw the animated figure of the README from the measured results.

The figure is a set of SVG files with CSS animations, which a browser plays inside an image element. All attributes
hold the final state, so a viewer that does not play animations, or is asked to reduce motion, shows the complete
figure. There is a wide and a narrow arrangement, each for a light and a dark page.
"""

import json
import math

from .config import RESULTS, ROOT

OUT = ROOT / "docs/overview"
SERVED = "mobilenet/all/none/linear"
CYCLE, FADE = 16.0, 15.3  # seconds of one repetition, and when the data begin to fade before the next one
EASE = (0.45, 0.0, 0.2, 1.0)
THEMES = {
    "light": {"page": "#ffffff", "ink": "#1f2328", "quiet": "#59636e", "grid": "#e4e7ea", "axis": "#b7bdc4"}
    | {"other": "#8c959f", "first": "#257de0", "second": "#f47230"},
    "dark": {"page": "#0d1117", "ink": "#f0f6fc", "quiet": "#9198a1", "grid": "#262c35", "axis": "#4a515b"}
    | {"other": "#7d8590", "first": "#338ced", "second": "#e76624"},
}
# the size of the image, and the place of each panel with the width and height of its plot
LAYOUTS = {
    "wide": (
        (880, 424),
        {"methods": (0, 0, 500, 424), "promotion": (536, 0, 344, 206), "monitor": (536, 226, 344, 198)},
    ),
    "narrow": (
        (400, 866),
        {"methods": (0, 0, 400, 400), "promotion": (0, 424, 400, 214), "monitor": (0, 660, 400, 206)},
    ),
}
STREAMS = {
    "field": "PlantDoc, 100%",
    "swapped_test": "Replaced background, 100%",
    "field, 25%": "PlantDoc, 25%",
    "swapped_test, 25%": "Replaced background, 25%",
    "field, 10%": "PlantDoc, 10%",
}


def measured():
    """The values that the figure shows, from the files that the two pipelines write."""

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    study = ROOT / "research/results"
    source, target = read(study / "source.json"), read(study / "matrix.json")
    release, evaluation = read(RESULTS / "release.json"), read(RESULTS / "evaluation.json")
    return {
        "methods": {
            name: [source[name]["color"], target[name]["test"]["interval"], target[name]["replication"]["interval"]]
            for name in target
        },
        "simulation": release["simulation"],
        "changes": evaluation["monitor"]["changes"],
    }


def eased(share):
    """Progress of a movement with the timing function EASE after a share of its duration."""
    x1, y1, x2, y2 = EASE

    def curve(a, b, t):
        return 3 * a * t * (1 - t) ** 2 + 3 * b * t**2 * (1 - t) + t**3

    low, high = 0.0, 1.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if curve(x1, x2, middle) < share else (low, middle)
    return curve(y1, y2, low)


class Drawing:
    """Collects the elements and the keyframes of one image."""

    def __init__(self, size, colors, title, description):
        self.size, self.colors, self.title, self.description = size, colors, title, description
        self.still, self.data, self.frames = [], [], {}

    def motion(self, *states):
        """The style of an element that passes through states (seconds, declarations, timing of the next step)."""
        steps = [f"0%{{{states[0][1]}}}"]
        for seconds, declarations, *timing in states:
            pace = f";animation-timing-function:{timing[0]}" if timing else ""
            steps.append(f"{100 * seconds / CYCLE:.2f}%{{{declarations}{pace}}}")
        body = "".join([*steps, f"100%{{{states[-1][1]}}}"])
        name = self.frames.setdefault(body, f"m{len(self.frames)}")
        return f"animation:{name} {CYCLE:g}s linear infinite"

    def appear(self, seconds, duration=0.4):
        return self.motion((seconds, "opacity:0"), (seconds + duration, "opacity:1"))

    def draw(self, start, end, pace="linear"):
        """A line with pathLength 1 that is drawn from its first to its last point."""
        dash = "stroke-dasharray:1 2;stroke-dashoffset"  # only in the animation, so that the line at rest is solid
        return self.motion((start, f"{dash}:1.02", pace), (end, f"{dash}:0"))

    def text(self, x, y, content, kind="", anchor="start", style="", still=False):
        place = self.still if still else self.data
        attributes = f' class="{kind}"' if kind else ""
        attributes += f' text-anchor="{anchor}"' if anchor != "start" else ""
        attributes += f' style="{style}"' if style else ""
        place.append(f'<text x="{x:.1f}" y="{y:.1f}"{attributes}>{content}</text>')

    def line(self, points, kind, style="", still=False, length=False):
        place = self.still if still else self.data
        d = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
        attributes = ' pathLength="1"' if length else ""
        attributes += f' style="{style}"' if style else ""
        place.append(f'<path class="{kind}" d="{d}"{attributes}/>')

    def dot(self, x, y, radius, kind, style=""):
        attributes = f' style="{style}"' if style else ""
        self.data.append(f'<circle class="{kind}" cx="{x:.1f}" cy="{y:.1f}" r="{radius:g}"{attributes}/>')

    def svg(self):
        c, (width, height) = self.colors, self.size
        fade = self.motion((FADE, "opacity:1"), (FADE + 0.5, "opacity:0"))
        rules = [
            'text{font:13px -apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans",Helvetica,Arial,sans-serif;'
            f"fill:{c['ink']}}}",
            f".h{{font-weight:600;font-size:14px}}.q{{fill:{c['quiet']};font-size:12px}}.n{{font-weight:600;"
            f"font-size:15px;paint-order:stroke;stroke:{c['page']};stroke-width:4px;stroke-linejoin:round}}",
            "path{fill:none;stroke-linecap:round;stroke-linejoin:round}",
            f".grid{{stroke:{c['grid']}}}.axis{{stroke:{c['axis']}}}",
            f".chance{{stroke:{c['quiet']};stroke-dasharray:3 4}}",
            f".other{{stroke:{c['other']};stroke-width:1.2;stroke-opacity:.45}}.od{{fill:{c['other']};fill-opacity:.75}}",
            f".first{{stroke:{c['first']};stroke-width:2.5}}.second{{stroke:{c['second']};stroke-width:2.5}}",
            f".tail{{stroke:{c['first']};stroke-width:2.5;stroke-opacity:.35}}",
            f".fd{{fill:{c['first']};stroke:{c['page']};stroke-width:2}}"
            f".sd{{fill:{c['second']};stroke:{c['page']};stroke-width:2}}",
            f".ring{{fill:none;stroke:{c['second']};stroke-width:2;opacity:0;transform-box:fill-box;"
            "transform-origin:center}",
            *(f"@keyframes {name}{{{body}}}" for body, name in self.frames.items()),
            "@media(prefers-reduced-motion:reduce){*{animation:none!important}}",
        ]
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'role="img" aria-labelledby="t d">\n<title id="t">{self.title}</title>\n<desc id="d">{self.description}'
            "</desc>\n<style>\n" + "\n".join(rules) + "\n</style>\n" + "\n".join(self.still) + f'\n<g style="{fade}">\n'
            "" + "\n".join(self.data) + "\n</g>\n</svg>\n"
        )


def methods_panel(drawing, place, methods):
    """Every method moves from its accuracy on PlantVillage to the one on each field collection."""
    left, top, width, height = place
    columns = [left + 52, left + 0.53 * width, left + width - 62]
    low, high = 20, 100
    upper, lower = top + 62, top + height - 40

    def y(value):
        return lower - (100 * value - low) / (high - low) * (lower - upper)

    drawing.text(left, top + 15, f"Balanced accuracy of {len(methods)} methods (%)", "h", still=True)
    drawing.line([(left + 1, top + 33), (left + 19, top + 33)], "first", still=True)
    drawing.text(left + 26, top + 37, "served classifier, 95% interval", "q", still=True)
    drawing.line([(left + 216, top + 33), (left + 234, top + 33)], "other", still=True)
    drawing.text(left + 241, top + 37, f"{len(methods) - 1} other methods", "q", still=True)
    for value in range(low, high + 1, 20):
        drawing.line([(left + 30, y(value / 100)), (columns[2] + 12, y(value / 100))], "grid", still=True)
        drawing.text(left + 24, y(value / 100) + 4, f"{value}", "q", "end", still=True)
    drawing.line([(left + 30, y(1 / 3)), (columns[2] + 12, y(1 / 3))], "chance", still=True)
    drawing.text(columns[0] + 9, y(1 / 3) - 6, "random assignment", "q", still=True)
    names = (("PlantVillage", "laboratory"), ("Tanzania 2023", "farms"), ("Tanzania 2025", "farms"))
    for x, (name, kind) in zip(columns, names, strict=True):
        drawing.line([(x, upper - 4), (x, lower)], "axis", still=True)
        drawing.text(x, lower + 19, name, anchor="middle", still=True)
        drawing.text(x, lower + 35, kind, "q", "middle", still=True)

    moves, pace = ((1.2, 3.0), (3.7, 5.5)), f"cubic-bezier({','.join(f'{v:g}' for v in EASE)})"
    first = drawing.appear(0.3, 0.6)
    drawn = [drawing.draw(*move, pace) for move in moves]
    arrived = [drawing.appear(end, 0.15) for _, end in moves]
    positions = [f"transform:translate({x - columns[0]:.1f}px,var(--{k}))" for k, x in zip("abc", columns, strict=True)]
    flight = drawing.motion(
        (0.3, f"{positions[0]};opacity:0"),
        (0.9, f"{positions[0]};opacity:1"),
        (moves[0][0], f"{positions[0]};opacity:1", pace),
        (moves[0][1], f"{positions[1]};opacity:1"),
        (moves[1][0], f"{positions[1]};opacity:1", pace),
        (moves[1][1], f"{positions[2]};opacity:1"),
        (moves[1][1] + 0.15, f"{positions[2]};opacity:0"),
    )
    for name in sorted(methods, key=lambda n: n == SERVED):  # the served classifier is drawn above the others
        served, heights = name == SERVED, [y(entry["value"]) for entry in methods[name]]
        line, dot, radius = ("first", "fd", 6) if served else ("other", "od", 3)
        for k in (0, 1):
            points = [(columns[k], heights[k]), (columns[k + 1], heights[k + 1])]
            drawing.line(points, line, drawn[k], length=True)
        if served:
            for x, entry, shown in zip(columns, methods[name], [first, *arrived], strict=True):
                ends = y(entry["low"]), y(entry["high"])
                drawing.line([(x, ends[0]), (x, ends[1])], line, shown)
                for end in ends:
                    drawing.line([(x - 4, end), (x + 4, end)], line, shown)
        for x, height_, shown in zip(columns, heights, [first, *arrived], strict=True):
            drawing.dot(x, height_, radius, dot, shown)
        variables = ";".join(f"--{k}:{h - heights[0]:.1f}px" for k, h in zip("abc", heights, strict=True))
        drawing.data.append(f'<g opacity="0" style="{variables};{flight}">')
        drawing.dot(columns[0], heights[0], radius, dot)
        if served:
            numbers(drawing, columns[0] + 11, heights[0] - 9, [entry["value"] for entry in methods[name]], moves)
        drawing.data.append("</g>")
        if served:
            for x, height_, entry, shown in zip(columns, heights, methods[name], [first, *arrived], strict=True):
                drawing.text(x + 11, height_ - 9, f"{100 * entry['value'] + 1e-9:.1f}", "n", style=shown)


def numbers(drawing, x, y, values, moves, count=18):
    """The number beside a moving point, which follows the height of the point."""
    for (start, end), old, new in zip(moves, values[:-1], values[1:], strict=True):
        step = (end - start) / count
        for k in range(count):
            value = old + (new - old) * eased((k + 0.5) / count)
            shown = drawing.motion(
                (0, "opacity:0", "step-end"),
                (start + k * step, "opacity:1", "step-end"),
                (start + (k + 1) * step, "opacity:0", "step-end"),
            )
            drawing.data.append(
                f'<text x="{x:.1f}" y="{y:.1f}" class="n" opacity="0" style="{shown}">{100 * value:.1f}</text>'
            )


def promotion_panel(drawing, place, simulation, at=0.2):
    """How often each decision rule releases a candidate that recognizes fewer healthy leaves."""
    left, top, width, height = place
    losses, rules = simulation["loss_of_healthy_recall"], ("released_despite_loss_plain", "released_despite_loss")
    start, end, upper, lower = left + 34, left + width - 12, top + 34, top + height - 42

    def point(loss, share):
        return start + loss / losses[-1] * (end - start), lower - share * (lower - upper)

    drawing.text(left, top + 15, "Promotion probability of an inferior model (%)", "h", still=True)
    for value in (0, 50, 100):
        drawing.line([(start, point(0, value / 100)[1]), (end, point(0, value / 100)[1])], "grid", still=True)
        drawing.text(start - 7, point(0, value / 100)[1] + 4, f"{value}", "q", "end", still=True)
    for value in range(0, 41, 10):
        drawing.text(point(value / 100, 0)[0], lower + 17, f"{value}", "q", "middle", still=True)
    drawing.text((start + end) / 2, lower + 35, "loss of recall on healthy leaves (points)", "q", "middle", still=True)
    index = losses.index(at)
    guide, shown = drawing.draw(4.2, 4.7), drawing.appear(4.6)
    for rule, line in zip(rules, ("second", "first"), strict=True):
        drawing.line(
            [point(a, b) for a, b in zip(losses, simulation[rule], strict=True)],
            line,
            drawing.draw(1.2, 4.0),
            length=True,
        )
    drawing.line([point(at, 0), point(at, simulation[rules[0]][index])], "axis", guide, length=True)
    (x, above), (_, below) = (point(at, simulation[rule][index]) for rule in rules)
    drawing.dot(x, above, 5, "sd", shown)
    drawing.dot(x, below, 5, "fd", shown)
    drawing.text(x + 9, above - 4, f"{100 * simulation[rules[0]][index]:.0f}", "n", style=shown)
    drawing.text(x + 9, below - 8, f"{100 * simulation[rules[1]][index]:.0f}", "n", style=shown)
    drawing.text(x - 6, above + 21, "mean accuracy only", "q", "end", shown)
    drawing.text(x - 6, point(at, 0.4)[1] + 4, "proposed procedure", "q", "end", shown)


def monitor_panel(drawing, place, changes, begin=2.4, pace=1.3):
    """The images that pass until the alarm, on a logarithmic axis that all streams follow at the same speed."""
    left, top, width, height = place
    start, end = left + 174, left + width - 18
    upper, lower = top + 32, top + height - 38
    pitch = (lower - upper) / len(STREAMS)

    def x(images):
        return start + math.log10(images) / 3 * (end - start)

    drawing.text(left, top + 15, "Images until the distribution shift alarm", "h", still=True)
    for images in (1, 10, 100, 1000):
        drawing.line([(x(images), upper), (x(images), lower)], "grid", still=True)
        drawing.text(x(images), lower + 17, f"{images:,}", "q", "middle", still=True)
    drawing.text((start + end) / 2, lower + 34, "median and 90th percentile", "q", "middle", still=True)
    for row, (stream, name) in enumerate(STREAMS.items()):
        y, median, tail = upper + (row + 0.5) * pitch, changes[stream]["median"], changes[stream]["p90"]
        drawing.text(start - 10, y + 4, name, "q", "end", still=True)
        reached = begin + pace * math.log10(median or 1000)
        drawing.line(
            [(x(1), y), (x(median or 1000), y)],
            "first" if median else "tail",
            drawing.draw(begin, reached),
            length=True,
        )
        if median is None:
            drawing.text(end, y - 6, "no alarm within 1,000", "q", "end", drawing.appear(reached))
            continue
        if tail > median:
            last = begin + pace * math.log10(tail)
            drawing.line([(x(median), y), (x(tail), y)], "tail", drawing.draw(reached, last), length=True)
        pulse = drawing.motion(
            (reached, "opacity:0;transform:scale(1)"),
            (reached + 0.05, "opacity:.9;transform:scale(1)", "ease-out"),
            (reached + 0.9, "opacity:0;transform:scale(3.4)"),
        )
        drawing.dot(x(median), y, 5, "ring", pulse)
        drawing.dot(x(median), y, 5, "sd", drawing.appear(reached, 0.1))
        drawing.text(x(median) - 9, y - 6, f"{median:.0f}", "n", "end", drawing.appear(reached, 0.1))


def figure(values, layout, theme):
    size, places = LAYOUTS[layout]
    served = [f"{100 * entry['value'] + 1e-9:.1f}%" for entry in values["methods"][SERVED]]
    drawing = Drawing(
        size,
        THEMES[theme],
        "Results on distribution shift, model promotion and monitoring",
        f"The balanced accuracy of the served classifier is {served[0]} on PlantVillage, {served[1]} on the Tanzanian "
        f"collection of 2023 and {served[2]} on the collection of 2025. The other panels show how often two decision "
        "rules promote an inferior model, and how many images pass until the monitor raises an alarm.",
    )
    methods_panel(drawing, places["methods"], values["methods"])
    promotion_panel(drawing, places["promotion"], values["simulation"])
    monitor_panel(drawing, places["monitor"], values["changes"])
    return drawing.svg()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    values = measured()
    for layout in LAYOUTS:
        for theme in THEMES:
            (OUT / f"{layout}-{theme}.svg").write_text(figure(values, layout, theme), encoding="utf-8")


if __name__ == "__main__":
    main()
