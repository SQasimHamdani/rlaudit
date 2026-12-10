"""Turn an audit result into Markdown, JSON or CSV. ASCII only."""
import csv
import io
import json

from .stats import MIN_SEEDS

HEADERS = (
    "Environment",
    "Agent",
    "Mean return [95%]",
    "IQM [95%]",
    "Difference from random [95%]",
    "P(beats random) [95%]",
    "Verdict",
)
LIMITS = (
    "Limits: tabular agents on toy tasks say nothing about deep reinforcement learning; "
    'a bootstrap over seeds is approximate; "not shown" means the data did not settle the question, '
    "not that two agents are equal. Each verdict is at 95% on its own, with no correction for "
    "multiple comparisons, and with few seeds a verdict appears more often than that suggests."
)
CUSTOM = (
    "Agents loaded from a file ({names}) use settings that rlaudit did not choose or check; "
    "the fixed settings above apply to the built-in agents only."
)
NO_WIDTH = (
    "* every resample gave the same value, so the interval has no width. It describes these seeds "
    "only and is not certainty."
)


def _value(value: float, interval: list[float] | None) -> str:
    span = "n/a" if interval is None else f"{interval[0]:.3f}, {interval[1]:.3f}"
    mark = "*" if interval is not None and interval[0] == interval[1] else ""
    return f"{value:.3f} [{span}]{mark}"


def render_markdown(result: dict) -> str:
    has_intervals = any(
        row["mean_ci"] is not None for rows in result["environments"].values() for row in rows.values()
    )
    intervals = (
        "Intervals are 95% bootstrap intervals over seeds."
        if has_intervals
        else f"Too few seeds for intervals (at least {MIN_SEEDS} are needed), so they show n/a."
    )
    lines = [
        f"rlaudit: {result['seeds']} seed{'' if result['seeds'] == 1 else 's'}, {result['eval_episodes']} evaluation episodes each. "
        + intervals,
        "",
        "| " + " | ".join(HEADERS) + " |",
        "|" + "---|" * len(HEADERS),
    ]
    for env_name, rows in result["environments"].items():
        for agent_name, row in rows.items():
            cells = [
                env_name,
                agent_name,
                _value(row["mean"], row["mean_ci"]),
                _value(row["iqm"], row["iqm_ci"]),
            ]
            if "verdict" in row:
                cells += [
                    _value(row["difference"], row["difference_ci"]),
                    _value(row["probability_of_improvement"], row["probability_of_improvement_ci"]),
                    row["verdict"],
                ]
            else:
                cells += ["-", "-", "(baseline)"]
            lines.append("| " + " | ".join(cells) + " |")
    if any("]*" in line for line in lines):
        lines += ["", NO_WIDTH]
    lines += ["", LIMITS]
    if result.get("custom_agents"):
        lines += ["", CUSTOM.format(names=", ".join(result["custom_agents"]))]
    return "\n".join(lines) + "\n"


def to_json(result: dict) -> str:
    return json.dumps(result, indent=2) + "\n"


def to_csv(result: dict) -> str:
    """One line per environment, agent and seed."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["environment", "agent", "seed", "score"])
    for env_name, rows in result["environments"].items():
        for agent_name, row in rows.items():
            for seed, score in enumerate(row["scores"]):
                writer.writerow([env_name, agent_name, seed, score])
    return buffer.getvalue()
