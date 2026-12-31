"""Image operations. Training, evaluation and serving all call `preprocess` from here."""

import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# what the camera's rotation flag asks for
TURNS = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def centre(width, height):
    """The part of a photograph that the network sees, as (left, top, right, bottom).

    It is the centre square of the photograph after its shorter side has been resized to 224 pixels.
    """
    scale = SIZE / min(width, height)
    box = []
    for side in (width, height):
        resized = max(SIZE, round(side * scale))
        start = (resized - SIZE) // 2
        box.append((start * side / resized, min(side, (start + SIZE) * side / resized)))
    (left, right), (top, bottom) = box
    return left, top, right, bottom


def preprocess(image):
    """Turn a PIL image of any size into the network input, a float32 array of shape (3, 224, 224).

    Only the centre square is resized. The largest image made on the way is 224 pixels wide and no higher than
    the photograph, whatever its shape. The camera's rotation flag is applied at the end, and the channels are
    standardised with the ImageNet statistics.
    """
    turn = TURNS.get(image.getexif().get(0x0112))
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize((SIZE, SIZE), Image.Resampling.BICUBIC, box=centre(*image.size))
    if turn is not None:
        image = image.transpose(turn)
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
