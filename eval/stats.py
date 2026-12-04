"""Summary statistics: means with bootstrap 95% intervals, a paired permutation test."""

from __future__ import annotations

import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

RESAMPLES = 10_000


@dataclass(frozen=True)
class Estimate:
    """A mean over items with its 95% bootstrap percentile interval.

    Attributes:
        mean: Mean of the per-item scores (0..1 for shares).
        low: 2.5th percentile of the bootstrap means.
        high: 97.5th percentile of the bootstrap means.
        n: Number of items (queries, photos, products).
    """

    mean: float
    low: float
    high: float
    n: int


def estimate(scores: Sequence[float], seed: int = 0) -> Estimate:
    """Mean and bootstrap 95% interval (items resampled with replacement)."""
    if not scores:
        return Estimate(0.0, 0.0, 0.0, 0)
    rng = random.Random(seed)
    n = len(scores)
    means = sorted(sum(rng.choices(scores, k=n)) / n for _ in range(RESAMPLES))
    return Estimate(sum(scores) / n, means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1], n)


def paired_p_value(a: Sequence[float], b: Sequence[float], seed: int = 0) -> float:
    """Two-sided sign-flip permutation p-value for mean(a - b) != 0.

    Returns:
        The share of random sign flips whose mean difference is at least as large as the
        observed one; at least ``1 / (RESAMPLES + 1)``.
    """
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    observed = abs(sum(diffs))
    rng = random.Random(seed)
    extreme = sum(
        abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12
        for _ in range(RESAMPLES)
    )
    return (extreme + 1) / (RESAMPLES + 1)


def median_seconds(durations_ms: Sequence[float]) -> float:
    """Median of durations in milliseconds, in seconds."""
    return statistics.median(durations_ms) / 1000


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (``q`` in 0..100) of a non-empty sample."""
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * q // 100))  # ceil(n * q / 100)
    return ordered[int(rank) - 1]


def describe_ms(values: Sequence[float]) -> dict[str, float]:
    """Min, mean, median, p90, p95 and max of durations in ms, rounded to 0.1 ms."""
    if not values:
        return {}
    summary = {
        "min": min(values),
        "mean": sum(values) / len(values),
        "median": statistics.median(values),
        "p90": percentile(values, 90),
        "p95": percentile(values, 95),
        "max": max(values),
    }
    return {k: round(v, 1) for k, v in summary.items()} | {"n": len(values)}
