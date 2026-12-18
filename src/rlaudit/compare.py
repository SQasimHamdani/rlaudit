"""Compare two agents with each other on the same seeds."""
from typing import Callable

from .agents import AGENTS
from .report import NO_WIDTH, _value
from .protocol import _against_baseline, _checked_seed, _summary
from .stats import MIN_SEEDS


def compare_verdict(low: float, high: float, n_seeds: int, first: str, second: str) -> str:
    """Wording for a first-minus-second interval. "not shown" does not mean "equal"."""
    if n_seeds < MIN_SEEDS:
        return "not shown (too few seeds)"
    if low > 0:
        return f"{first} better: shown"
    if high < 0:
        return f"{second} better: shown"
    return "not shown"


def run_compare(env_names: list[str], first: str, second: str, seeds: int,
                progress: Callable[[str], None] = lambda message: None, registry: dict = AGENTS) -> dict:
    """Run both agents on seeds ``0..seeds-1`` of every environment and compare them seed by seed."""
    environments = {}
    for env_name in dict.fromkeys(env_names):
        scores = {}
        for agent_name in (first, second):
            progress(f"running {agent_name} on {env_name} ({seeds} seeds)")
            scores[agent_name] = [_checked_seed(env_name, agent_name, seed, registry) for seed in range(seeds)]
        row = _against_baseline(scores[first], scores[second])  # paired by seed
        interval = row["difference_ci"] or [0.0, 0.0]
        row["verdict"] = compare_verdict(interval[0], interval[1], seeds, first, second)
        row["scores"] = scores
        row["summary"] = {name: _summary(values) for name, values in scores.items()}
        environments[env_name] = row
    return {"agents": [first, second], "seeds": seeds, "environments": environments}


def render_compare(result: dict) -> str:
    first, second = result["agents"]
    seeds = result["seeds"]
    lines = [
        f"rlaudit compare: {first} against {second}, {seeds} seed{'' if seeds == 1 else 's'}, same seeds for both.",
        "",
        f"| Environment | {first} mean | {second} mean | Difference [95%] | P({first} beats {second}) [95%] | Verdict |",
        "|---|---|---|---|---|---|",
    ]
    for env_name, row in result["environments"].items():
        lines.append(
            f"| {env_name} | {row['summary'][first]['mean']:.3f} | {row['summary'][second]['mean']:.3f} "
            f"| {_value(row['difference'], row['difference_ci'])} "
            f"| {_value(row['probability_of_improvement'], row['probability_of_improvement_ci'])} "
            f"| {row['verdict']} |")
    if any("]*" in line for line in lines):
        lines += ["", NO_WIDTH]
    lines += [
        "",
        'Limits: "not shown" means the data did not settle the question, not that the agents are equal. '
        "Each verdict is at 95% on its own, with no correction for several environments, and a bootstrap over "
        f"seeds is approximate. At least {MIN_SEEDS} seeds are needed for any verdict. "
        "Use `rlaudit budget` to estimate how many seeds a small difference needs.",
    ]
    return "\n".join(lines) + "\n"
