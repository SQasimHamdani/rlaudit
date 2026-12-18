"""Estimate how many seeds are needed to show a claimed difference between two agents."""
import math
from typing import Callable, Sequence

import numpy as np

from .protocol import _checked_seed
from .stats import MIN_SEEDS, bootstrap_ci

# Two-sided 95% interval and an 80% chance of excluding zero: z(0.975) + z(0.80).
Z_TOTAL = 1.959964 + 0.841621
# Pilot seeds start here, so they are not the seeds a later `rlaudit run` uses.
PILOT_FIRST_SEED = 1000
# Anything above this is out of reach; the cap also stops a tiny difference from overflowing.
MOST_SEEDS = 1_000_000_000


def _seeds_for(spread: float, difference: float) -> int:
    ratio = min(Z_TOTAL * spread / difference, math.sqrt(MOST_SEEDS))
    return max(MIN_SEEDS, min(MOST_SEEDS, math.ceil(ratio * ratio)))


def seed_budget(differences: Sequence[float], difference: float) -> dict:
    """``differences`` are per-seed pilot values of A - B; ``difference`` is the claimed gap."""
    array = np.asarray(differences, dtype=float)
    spread = float(array.std(ddof=1))
    estimate = {"observed": float(array.mean()), "spread": spread, "seeds": None, "seeds_range": None}
    # A pilot with no variation says nothing about how much seeds differ.
    if np.ptp(array) > 0:
        low, high = bootstrap_ci(array, statistic=lambda sample: sample.std(ddof=1))
        estimate["seeds"] = _seeds_for(spread, difference)
        estimate["seeds_range"] = [_seeds_for(low, difference), _seeds_for(high, difference)]
    return estimate


def run_budget(env_names: list[str], first: str, second: str, difference: float, pilot: int,
               registry: dict, progress: Callable[[str], None] = lambda message: None) -> dict:
    environments = {}
    for env_name in dict.fromkeys(env_names):
        scores = []
        for agent_name in (first, second):
            progress(f"running {agent_name} on {env_name} ({pilot} pilot seeds)")
            scores.append(np.array([_checked_seed(env_name, agent_name, PILOT_FIRST_SEED + index, registry)
                                    for index in range(pilot)]))
        environments[env_name] = seed_budget(scores[0] - scores[1], difference)
    return environments


def render_budget(environments: dict, first: str, second: str, difference: float, pilot: int) -> str:
    lines = [
        f"rlaudit budget: {first} minus {second}, claimed difference {difference:g}, {pilot} pilot seeds.",
        "Seeds needed for an 80% chance that a 95% interval excludes zero.",
        "",
        "| Environment | Pilot difference | Pilot spread (sd) | Seeds needed | Likely range |",
        "|---|---|---|---|---|",
    ]
    for env_name, row in environments.items():
        if row["seeds"] is None:
            seeds, span = "no estimate", "the pilot did not vary"
        else:
            seeds, span = str(row["seeds"]), f"{row['seeds_range'][0]} to {row['seeds_range'][1]}"
        lines.append(f"| {env_name} | {row['observed']:.3f} | {row['spread']:.3f} | {seeds} | {span} |")
    lines += [
        "",
        "Limits: a rough estimate (normal approximation) from a small pilot. In a simulation the range held the true number about 80% of the time with 10 pilot seeds, so it is not a 95% interval. The difference is in each "
        "environment's own return units, so one value rarely suits every environment. Skewed scores can "
        f"need more seeds than shown. {MIN_SEEDS} is the fewest rlaudit gives a verdict on. "
        "`rlaudit run` compares each agent with random only, not these two with each other.",
    ]
    return "\n".join(lines) + "\n"
