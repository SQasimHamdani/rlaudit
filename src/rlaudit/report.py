"""Turn an audit result into Markdown, JSON or CSV. ASCII only."""
import csv
import io
import json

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
    "not that two agents are equal."
)


def _value(value: float, interval: list[float] | None) -> str:
    span = "n/a" if interval is None else f"{interval[0]:.3f}, {interval[1]:.3f}"
    return f"{value:.3f} [{span}]"


def render_markdown(result: dict) -> str:
    lines = [
        f"rlaudit: {result['seeds']} seeds, {result['eval_episodes']} evaluation episodes each. "
        "Intervals are 95% bootstrap intervals over seeds.",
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
    lines += ["", LIMITS]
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
