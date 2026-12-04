"""PyTorch helpers shared by the SigLIP 2 and BGE-M3 encoders.

Kept apart so the two encoders contain only what is specific to their model, and so this
logic can be unit-tested on CPU tensors without loading any model.
"""

from __future__ import annotations

import logging

import torch

from app.tools.encoders.base import Vector

logger = logging.getLogger(__name__)

_DEVICES = ("auto", "cuda", "cpu")


def resolve_device(preference: str) -> str:
    """Pick the device a model should run on.

    Args:
        preference: ``auto`` (CUDA when available, else CPU), ``cuda`` or ``cpu``.

    Returns:
        ``"cuda"`` or ``"cpu"``. ``cuda`` falls back to ``cpu`` with a warning when no
        CUDA device is present, so a misconfigured machine still serves (slowly) instead
        of failing to start.

    Raises:
        ValueError: If ``preference`` is not one of the three values.
    """
    if preference not in _DEVICES:
        raise ValueError(f"Unknown device {preference!r}; expected one of {_DEVICES}")
    available = torch.cuda.is_available()
    if preference == "cpu":
        return "cpu"
    if preference == "cuda" and not available:
        logger.warning("MODEL_DEVICE=cuda but no CUDA device is available; using the CPU.")
    return "cuda" if available else "cpu"


def l2_normalize(embeddings: torch.Tensor) -> torch.Tensor:
    """Scale every row to unit length along the last dimension.

    Args:
        embeddings: Tensor of shape ``(batch, dim)``.

    Returns:
        A tensor of the same shape whose rows have an L2 norm of 1.
    """
    return embeddings / embeddings.norm(p=2, dim=-1, keepdim=True)


def to_vectors(embeddings: torch.Tensor) -> list[Vector]:
    """Convert a ``(batch, dim)`` tensor on any device and dtype into Python float lists.

    fp16 values are widened to fp32 first, so the floats sent to Pinecone are exact
    copies of the model output rather than rounded twice.

    Args:
        embeddings: Tensor of shape ``(batch, dim)``.

    Returns:
        One list of ``dim`` floats per row.
    """
    return embeddings.detach().to(device="cpu", dtype=torch.float32).tolist()


def release_cuda_cache() -> None:
    """Return cached, unused GPU memory to the driver.

    Called after each batch: on a 4 GB GPU shared by two models, the caching allocator
    would otherwise keep the peak of the largest batch reserved.
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
