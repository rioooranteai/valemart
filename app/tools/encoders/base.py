"""Encoder contracts: ``BaseImageEncoder``, ``BaseTextEncoder``, ``EncoderInfo`` and errors.

Images and text have separate contracts. The old ``BaseEmbeddingModel`` forced every
model to implement both ``encode_images`` and ``encode_text``, so BGE-M3 carried a method
that could only raise ``NotImplementedError``.

Contract for every implementation:

- Vectors are L2-normalised, so a dot product equals the cosine similarity used by the
  Pinecone indexes.
- Every vector has exactly ``dim`` floats; a model that produces anything else is a
  configuration error and raises ``EncoderError``.
- ``encode`` is thread-safe. Implementations serialise their forward passes, so two
  requests never run the same model on the GPU at once.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

from PIL import Image

Vector = list[float]


@dataclass(frozen=True)
class EncoderInfo:
    """What an encoder is running, for logs and the readiness check.

    Attributes:
        model: Model identifier, e.g. ``google/siglip2-base-patch16-256``.
        device: Device the model runs on (``cuda`` or ``cpu``).
        dim: Length of every output vector.
    """

    model: str
    device: str
    dim: int


class EncoderError(Exception):
    """An encoder failed to load or to produce valid vectors."""


class BaseImageEncoder(ABC):
    """Turns product photos into vectors for the image index."""

    @property
    @abstractmethod
    def info(self) -> EncoderInfo:
        """Model, device and output dimension."""

    @abstractmethod
    def encode(self, images: Sequence[Image.Image]) -> list[Vector]:
        """Encode RGB images into L2-normalised vectors.

        Args:
            images: One or more images, already converted to RGB.

        Returns:
            One vector of ``info.dim`` floats per image, in input order.

        Raises:
            EncoderError: If the model fails or returns vectors of the wrong size.
        """

    def encode_one(self, image: Image.Image) -> Vector:
        """Encode a single image.

        Args:
            image: An RGB image.

        Returns:
            Its vector.

        Raises:
            EncoderError: See ``encode``.
        """
        return self.encode([image])[0]


class BaseTextEncoder(ABC):
    """Turns product texts and search queries into vectors for the text index."""

    @property
    @abstractmethod
    def info(self) -> EncoderInfo:
        """Model, device and output dimension."""

    @abstractmethod
    def encode(self, texts: Sequence[str]) -> list[Vector]:
        """Encode texts into L2-normalised vectors.

        Args:
            texts: One or more non-empty strings.

        Returns:
            One vector of ``info.dim`` floats per text, in input order.

        Raises:
            EncoderError: If the model fails or returns vectors of the wrong size.
        """

    def encode_one(self, text: str) -> Vector:
        """Encode a single text.

        Args:
            text: A non-empty string.

        Returns:
            Its vector.

        Raises:
            EncoderError: See ``encode``.
        """
        return self.encode([text])[0]


def check_dimensions(vectors: Sequence[Sequence[float]], expected: int, model: str) -> None:
    """Raise if any vector does not have the expected length.

    Shared by the implementations so a wrong model name or config is caught at the first
    encode (normally the start-up warm-up), not as a cryptic Pinecone error later.

    Args:
        vectors: The vectors an encoder produced.
        expected: The configured dimension.
        model: Model identifier, for the error message.

    Raises:
        EncoderError: On the first vector with another length.
    """
    for vector in vectors:
        if len(vector) != expected:
            raise EncoderError(
                f"{model} produced {len(vector)}-dim vectors; the index expects {expected}."
            )
