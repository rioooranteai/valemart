"""Keep a result list varied: at most N colourways of one design.

H&M sells most designs in several colours, each its own article (``0706016001``,
``0706016002``, ...). Their photos and texts are nearly identical, so without a cap one
design can fill the top of a list. The cap keeps the first (best ranked) colourways and
drops the rest; the order of what remains is unchanged.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TypeVar

_T = TypeVar("_T")


def cap_per_design(
    items: Iterable[_T], design_of: Callable[[_T], str], max_per_design: int
) -> list[_T]:
    """Drop items beyond the first ``max_per_design`` of each design.

    Args:
        items: Best first.
        design_of: The design key of an item (its ``product_code``).
        max_per_design: Colourways kept per design; 0 or less disables the cap.

    Returns:
        The kept items, in input order.
    """
    items = list(items)
    if max_per_design <= 0:
        return items
    seen: dict[str, int] = {}
    kept: list[_T] = []
    for item in items:
        design = design_of(item)
        if seen.get(design, 0) < max_per_design:
            seen[design] = seen.get(design, 0) + 1
            kept.append(item)
    return kept
