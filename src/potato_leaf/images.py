"""Image operations. Training, evaluation and serving all call `preprocess` from here."""

import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(image):
    """Turn a PIL image of any size into the network input, a float32 array of shape (3, 224, 224).

    The camera's rotation flag is applied, the shorter side is resized to 224 pixels, the centre
    square is kept, and the channels are standardised with the ImageNet statistics.
    """
    image = ImageOps.exif_transpose(image).convert("RGB")
    scale = SIZE / min(image.size)
    size = tuple(max(SIZE, round(side * scale)) for side in image.size)
    image = image.resize(size, Image.Resampling.BICUBIC)
    left, top = (size[0] - SIZE) // 2, (size[1] - SIZE) // 2
    image = image.crop((left, top, left + SIZE, top + SIZE))
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return ((pixels - MEAN) / STD).transpose(2, 0, 1)


def swap_background(color, segmented, rng):
    """Put the leaf on a random background that carries no information about its class.

    PlantVillage's segmented photo has black pixels outside the leaf. Those pixels are replaced by
    a mixture of one random colour and random texture at a random scale.
    """
    leaf = np.asarray(segmented.convert("RGB")).max(axis=2, keepdims=True) > 12
    photo = np.asarray(color.convert("RGB"), dtype=np.float32)
    cells = int(rng.integers(2, 24))
    texture = Image.fromarray(rng.integers(0, 256, (cells, cells, 3), dtype=np.uint8))
    texture = np.asarray(texture.resize(color.size, Image.Resampling.BICUBIC), dtype=np.float32)
    weight = rng.uniform()
    background = weight * texture + (1 - weight) * rng.integers(0, 256, 3)
    return Image.fromarray(np.where(leaf, photo, background).clip(0, 255).astype(np.uint8))


def vary_camera(image, rng):
    """Random quarter turn, light, contrast, blur and JPEG quality, as another camera would give."""
    image = image.rotate(90 * int(rng.integers(4)))
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.5, 1.5))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.7, 1.3))
    image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0, 2)))
    data = io.BytesIO()
    image.save(data, "JPEG", quality=int(rng.integers(30, 96)))
    return Image.open(data).convert("RGB")


# Fixed changes, used only for testing.
SHIFTS = {
    "rotated": lambda im: im.transpose(Image.Transpose.ROTATE_90),
    "darker": lambda im: ImageEnhance.Brightness(im).enhance(0.6),
    "blurred": lambda im: im.filter(ImageFilter.GaussianBlur(1.5)),
}
