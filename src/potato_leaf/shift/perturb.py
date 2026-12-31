"""Controlled changes of PlantVillage photographs that isolate one difference to field photographs each.

The disease of the leaf is the same before and after a change, so a change of the prediction shows a dependence on
the factor that was changed. The levels are fixed here and were not chosen by their effect on a classifier.
"""

import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def mask(segmented):
    """The leaf in PlantVillage's segmented photograph, whose pixels outside the leaf are black."""
    return np.asarray(segmented.convert("RGB")).max(axis=2) > 12


def box(leaf):
    rows, columns = np.flatnonzero(leaf.any(axis=1)), np.flatnonzero(leaf.any(axis=0))
    return columns[0], rows[0], columns[-1] + 1, rows[-1] + 1


def closer(color, segmented, share):
    """Crop to the central `share` of the leaf's bounding box, so that less of the background is visible."""
    left, top, right, bottom = box(mask(segmented))
    middle, centre = (left + right) / 2, (top + bottom) / 2
    side = share * max(right - left, bottom - top) / 2
    crop = tuple(round(v) for v in (middle - side, centre - side, middle + side, centre + side))
    return color.crop(crop).resize(color.size, Image.Resampling.BICUBIC)


def farther(color, segmented, share, texture):
    """Shrink the leaf to `share` of its size on the given background."""
    size = (round(color.width * share), round(color.height * share))
    canvas = texture.resize(color.size)
    leaf = Image.fromarray((255 * mask(segmented)).astype(np.uint8)).resize(size, Image.Resampling.BICUBIC)
    place = ((color.width - size[0]) // 2, (color.height - size[1]) // 2)
    canvas.paste(color.resize(size, Image.Resampling.BICUBIC), place, leaf)
    return canvas


def foliage(rng, size):
    """A background of overlapping green ellipses on brown soil, as a crude model of a potato field."""
    y, x = np.mgrid[: size[1], : size[0]]
    pixels = np.empty((size[1], size[0], 3))
    pixels[:] = rng.uniform((90, 65, 40), (140, 105, 75))
    for _ in range(40):
        cx, cy = rng.uniform(0, size[0]), rng.uniform(0, size[1])
        a, b, angle = rng.uniform(20, 70), rng.uniform(12, 35), rng.uniform(0, np.pi)
        u = (x - cx) * np.cos(angle) + (y - cy) * np.sin(angle)
        v = (y - cy) * np.cos(angle) - (x - cx) * np.sin(angle)
        inside = (u / a) ** 2 + (v / b) ** 2 < 1
        shade = rng.uniform(0.6, 1.2) * (1 - 0.3 * np.abs(v[inside] / b))
        pixels[inside] = rng.uniform((60, 95, 30), (130, 170, 80)) * shade[:, None]
    noise = rng.normal(0, 8, pixels.shape)
    image = Image.fromarray((pixels + noise).clip(0, 255).astype(np.uint8))
    return image.filter(ImageFilter.GaussianBlur(rng.uniform(1, 4)))


def on_foliage(color, segmented, rng):
    return Image.composite(color, foliage(rng, color.size), Image.fromarray(mask(segmented)))


def covered(color, segmented, share, rng):
    """Cover `share` of the leaf's bounding box with a rectangle in the colour of the healthy tissue."""
    left, top, right, bottom = box(mask(segmented))
    pixels = np.asarray(color).copy()
    width, height = (right - left) * np.sqrt(share), (bottom - top) * np.sqrt(share)
    x, y = rng.uniform(left, right - width), rng.uniform(top, bottom - height)
    tissue = pixels[mask(segmented)]
    pixels[round(y) : round(y + height), round(x) : round(x + width)] = np.median(tissue, axis=0)
    return Image.fromarray(pixels)


def compressed(image, quality):
    data = io.BytesIO()
    image.save(data, "JPEG", quality=quality)
    return Image.open(data).convert("RGB")


def coarser(image, side):
    small = image.resize((side, side), Image.Resampling.BOX)
    return small.resize(image.size, Image.Resampling.BICUBIC)


def warmer(image, gain):
    """Multiply red and divide blue by `gain`, as a different white balance would."""
    pixels = np.asarray(image, dtype=np.float64) * (gain, 1, 1 / gain)
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8))


FACTORS = {
    "background: segmented": lambda c, s, r: s,
    "background: foliage": on_foliage,
    "framing: 80% of the leaf": lambda c, s, r: closer(c, s, 0.8),
    "framing: 60% of the leaf": lambda c, s, r: closer(c, s, 0.6),
    "framing: 40% of the leaf": lambda c, s, r: closer(c, s, 0.4),
    "scale: 70% on foliage": lambda c, s, r: farther(c, s, 0.7, foliage(r, c.size)),
    "scale: 40% on foliage": lambda c, s, r: farther(c, s, 0.4, foliage(r, c.size)),
    "brightness: 60%": lambda c, s, r: ImageEnhance.Brightness(c).enhance(0.6),
    "brightness: 150%": lambda c, s, r: ImageEnhance.Brightness(c).enhance(1.5),
    "white balance: warm": lambda c, s, r: warmer(c, 1.2),
    "white balance: cold": lambda c, s, r: warmer(c, 1 / 1.2),
    "saturation: 150%": lambda c, s, r: ImageEnhance.Color(c).enhance(1.5),
    "blur: 1 pixel": lambda c, s, r: c.filter(ImageFilter.GaussianBlur(1)),
    "blur: 2 pixels": lambda c, s, r: c.filter(ImageFilter.GaussianBlur(2)),
    "resolution: 64 pixels": lambda c, s, r: coarser(c, 64),
    "compression: quality 15": lambda c, s, r: compressed(c, 15),
    "orientation: 45 degrees": lambda c, s, r: c.rotate(45, Image.Resampling.BICUBIC, fillcolor=c.getpixel((2, 2))),
    "orientation: 180 degrees": lambda c, s, r: c.rotate(180),
    "occlusion: 10%": lambda c, s, r: covered(c, s, 0.1, r),
    "occlusion: 25%": lambda c, s, r: covered(c, s, 0.25, r),
}


def perturbed(color, segmented, index):
    """Every change of one photograph, always drawn from the same seed."""
    rng = {name: np.random.default_rng([7, k, index]) for k, name in enumerate(FACTORS)}
    return {name: change(color, segmented, rng[name]) for name, change in FACTORS.items()}
