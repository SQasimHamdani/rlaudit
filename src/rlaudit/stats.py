"""Statistics for a handful of per-seed scores. All resampling is seeded, so results repeat."""
from typing import Callable, Sequence

import numpy as np

# With no real difference, 5 seeds gave a verdict about 16% of the time in simulation, 10 seeds about
# 10% and 30 seeds about 6%, against an intended 5%.
MIN_SEEDS = 10


def _scores(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("scores must be a non-empty list of finite numbers")
    return array


def iqm(values: Sequence[float]) -> float:
    """Interquartile mean: drop the lowest and highest quarter (rounded down), average the rest."""
    ordered = np.sort(_scores(values))
    trim = ordered.size // 4
    return float(ordered[trim : ordered.size - trim].mean())


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for ``statistic`` over ``values``."""
    array = _scores(values)
    rng = np.random.default_rng(seed)
    picks = rng.integers(array.size, size=(n_resamples, array.size))
    estimates = np.array([statistic(sample) for sample in array[picks]])
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(estimates, [tail, 1.0 - tail])
    return float(low), float(high)


def paired_difference_ci(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Interval for the mean of ``a - b``, where position ``i`` of both comes from the same seed."""
    first, second = _scores(a), _scores(b)
    if first.size != second.size:
        raise ValueError("paired scores must have the same length")
    return bootstrap_ci(first - second, np.mean, n_resamples, level, seed)


def probability_of_improvement(a: Sequence[float], b: Sequence[float]) -> float:
    """Chance that a score drawn from ``a`` beats one drawn from ``b``; ties count half."""
    first, second = _scores(a), _scores(b)
    difference = first[:, None] - second[None, :]
    return float((difference > 0).mean() + 0.5 * (difference == 0).mean())


def verdict(low: float, high: float, n_seeds: int) -> str:
    """Wording for an agent-minus-random interval. "not shown" does not mean "equal"."""
    if n_seeds < MIN_SEEDS:
        return "not shown (too few seeds)"
    if low > 0:
        return "shown"
    if high < 0:
        return "worse than random: shown"
    return "not shown"
