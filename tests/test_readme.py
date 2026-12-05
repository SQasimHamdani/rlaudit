import re
import shlex
from pathlib import Path

from rlaudit.cli import _parser

README = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")


def test_every_command_in_the_readme_parses():
    blocks = re.findall(r"^```bash$(.*?)^```", README, flags=re.MULTILINE | re.DOTALL)
    commands = [line[len("rlaudit") :] for block in blocks for line in block.splitlines()
                if line.startswith("rlaudit ")]
    assert len(commands) >= 4
    for command in commands:
        _parser().parse_args(shlex.split(command))


def test_the_readme_shows_example_output_for_every_environment():
    example = README.split("## Example output")[1].split("\n## ")[0]
    for name in ("corridor", "cliffwalk", "slipperygrid"):
        assert f"| {name} | qlearning |" in example
