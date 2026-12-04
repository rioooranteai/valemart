"""Distort a catalogue photo the way a shopper's photo differs: cropped, rotated, blurred."""

from __future__ import annotations

import random

from PIL import Image, ImageFilter


def distort(image: Image.Image, rng: random.Random) -> Image.Image:
    """Crop to 75-90% of each side, rotate 5-15 degrees either way, Gaussian blur 1-2 px.

    Args:
        image: RGB catalogue photo.
        rng: Source of randomness (seeded per photo for reproducibility).

    Returns:
        A new RGB image.
    """
    width, height = image.size
    keep_w, keep_h = rng.uniform(0.75, 0.9), rng.uniform(0.75, 0.9)
    left = rng.uniform(0, 1 - keep_w) * width
    top = rng.uniform(0, 1 - keep_h) * height
    cropped = image.crop((int(left), int(top), int(left + keep_w * width), int(top + keep_h * height)))
    angle = rng.uniform(5, 15) * rng.choice((-1, 1))
    rotated = cropped.rotate(angle, resample=Image.BICUBIC, fillcolor=(255, 255, 255))
    return rotated.filter(ImageFilter.GaussianBlur(rng.uniform(1.0, 2.0)))
