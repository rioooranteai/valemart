"""Read and check an uploaded photo before it reaches a model.

Checks, cheapest first: declared content type, size (read in chunks, stopping as soon as
the limit is passed, so a 2 GB upload is never held in memory), decodability, and pixel
count (protects against decompression bombs: a small PNG that expands to gigabytes).
"""

from __future__ import annotations

import asyncio
import io
import warnings
from dataclasses import dataclass

from fastapi import UploadFile
from PIL import Image, UnidentifiedImageError

from app.core.errors import PayloadTooLarge, UnsupportedMediaType, ValidationError

_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class UploadLimits:
    """Upload constraints.

    Attributes:
        max_bytes: Largest file accepted.
        allowed_types: Accepted content types.
        max_pixels: Largest width x height accepted.
    """

    max_bytes: int
    allowed_types: tuple[str, ...]
    max_pixels: int


async def read_image(upload: UploadFile, limits: UploadLimits) -> Image.Image:
    """Return the uploaded photo as a decoded RGB image.

    Args:
        upload: The multipart file.
        limits: The constraints to enforce.

    Returns:
        The image, RGB, fully loaded.

    Raises:
        UnsupportedMediaType: ``UNSUPPORTED_IMAGE_TYPE`` for a type outside the list.
        PayloadTooLarge: ``IMAGE_TOO_LARGE`` for a file or pixel count over the limit.
        ValidationError: ``INVALID_IMAGE`` when the bytes are not a readable image.
    """
    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    if content_type not in limits.allowed_types:
        raise UnsupportedMediaType(
            "Upload a JPEG, PNG or WebP photo.", code="UNSUPPORTED_IMAGE_TYPE"
        )
    data = await _read_capped(upload, limits.max_bytes)
    return await asyncio.to_thread(decode_image, data, limits.max_pixels)


async def _read_capped(upload: UploadFile, max_bytes: int) -> bytes:
    buffer = bytearray()
    while chunk := await upload.read(_CHUNK):
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            raise PayloadTooLarge(
                f"The photo is larger than {max_bytes // (1024 * 1024)} MB.",
                code="IMAGE_TOO_LARGE",
            )
    if not buffer:
        raise ValidationError("The uploaded file is empty.", code="INVALID_IMAGE")
    return bytes(buffer)


def decode_image(data: bytes, max_pixels: int) -> Image.Image:
    """Decode an uploaded photo, refusing files that are not images or too large.

    Public so the eval times the exact decode the upload path runs.

    Args:
        data: The uploaded bytes.
        max_pixels: Largest width x height accepted (``UPLOAD_MAX_PIXELS``).

    Returns:
        The decoded image.

    Raises:
        ValidationError: The bytes are not a readable image.
        PayloadTooLarge: The image has more than ``max_pixels`` pixels.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(data))
            width, height = image.size  # header only; nothing decoded yet
            if width * height > max_pixels:
                raise PayloadTooLarge(
                    "The photo has too many pixels.", code="IMAGE_TOO_LARGE"
                )
            image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValidationError("The file is not a readable image.", code="INVALID_IMAGE") from exc
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise PayloadTooLarge("The photo has too many pixels.", code="IMAGE_TOO_LARGE") from exc
    return image.convert("RGB")
