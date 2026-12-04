"""Distort a catalogue photo the way a shopper's photo differs: cropped, rotated, blurred.

Each photo gets one random draw of the three settings; ``conditions`` applies them alone
and together, so the report can show what each one costs.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from PIL import Image, ImageFilter

# Report order: the clean photo first, then each distortion alone, then all of them.
CONDITIONS: tuple[str, ...] = ("none", "crop", "rotate", "blur", "all")


@dataclass(frozen=True)
class Settings:
    """One random draw.

    Attributes:
        keep: Share of the width and height kept by the crop (0.75 to 0.9 each).
        offset: Crop position as a share of the free margin (0 to 1, each axis).
        angle: Rotation in degrees, 5 to 15 either way.
        blur: Gaussian blur radius in pixels, 1 to 2.
    """

    keep: tuple[float, float]
    offset: tuple[float, float]
    angle: float
    blur: float


def draw(rng: random.Random) -> Settings:
    """Draw the settings for one photo."""
    keep = (rng.uniform(0.75, 0.9), rng.uniform(0.75, 0.9))
    offset = (rng.random(), rng.random())
    return Settings(keep, offset, rng.uniform(5, 15) * rng.choice((-1, 1)), rng.uniform(1.0, 2.0))


def _crop(image: Image.Image, s: Settings) -> Image.Image:
    width, height = image.size
    w, h = s.keep[0] * width, s.keep[1] * height
    left, top = s.offset[0] * (width - w), s.offset[1] * (height - h)
    return image.crop((int(left), int(top), int(left + w), int(top + h)))


def _rotate(image: Image.Image, s: Settings) -> Image.Image:
    return image.rotate(s.angle, resample=Image.BICUBIC, fillcolor=(255, 255, 255))


def _blur(image: Image.Image, s: Settings) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(s.blur))


def apply(image: Image.Image, s: Settings) -> dict[str, Image.Image]:
    """The photo under every condition of ``CONDITIONS``, from given settings."""
    return {
        "none": image,
        "crop": _crop(image, s),
        "rotate": _rotate(image, s),
        "blur": _blur(image, s),
        "all": _blur(_rotate(_crop(image, s), s), s),
    }


def conditions(image: Image.Image, rng: random.Random) -> dict[str, Image.Image]:
    """The photo under every condition of ``CONDITIONS``, from one draw of settings.

    Args:
        image: RGB catalogue photo.
        rng: Source of randomness (seeded per photo for reproducibility).

    Returns:
        ``{"none": original, "crop": ..., "rotate": ..., "blur": ..., "all": crop+rotate+blur}``.
    """
    s = draw(rng)
    return {
        "none": image,
        "crop": _crop(image, s),
        "rotate": _rotate(image, s),
        "blur": _blur(image, s),
        "all": _blur(_rotate(_crop(image, s), s), s),
    }
