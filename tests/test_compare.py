import json

import pytest

from rlaudit.cli import main
from rlaudit.compare import compare_verdict, run_compare


def test_verdict_wording_names_the_better_agent_only_when_the_interval_excludes_zero():
    assert compare_verdict(0.1, 0.4, 30, "a", "b") == "a better: shown"
    assert compare_verdict(-0.4, -0.1, 30, "a", "b") == "b better: shown"
    assert compare_verdict(-0.1, 0.4, 30, "a", "b") == "not shown"
    assert compare_verdict(0.0, 0.0, 5, "a", "b") == "not shown (too few seeds)"


def test_comparing_an_agent_with_a_clearly_worse_one_shows_it():
    result = run_compare(["corridor"], "qlearning", "random", seeds=10)
    row = result["environments"]["corridor"]
    assert row["difference"] > 0.3
    assert row["verdict"] == "qlearning better: shown"
    assert row["scores"]["qlearning"] and len(row["scores"]["random"]) == 10


def test_a_zero_width_interval_is_marked():
    from rlaudit.compare import render_compare

    result = run_compare(["corridor"], "qlearning", "random", seeds=10)
    assert "]*" in render_compare(result) and "no width" in render_compare(result)


def test_the_same_seeds_give_the_same_result():
    assert run_compare(["corridor"], "qlearning", "sarsa", seeds=10) == run_compare(
        ["corridor"], "qlearning", "sarsa", seeds=10)


def test_compare_command_prints_a_table_and_writes_json(tmp_path, capsys):
    out = tmp_path / "c.json"
    assert main(["compare", "--agents", "qlearning,random", "--envs", "corridor", "--seeds", "10",
                 "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "| corridor |" in text and "qlearning better: shown" in text and text.isascii()
    assert json.loads(out.read_text())["agents"] == ["qlearning", "random"]


@pytest.mark.parametrize("extra", [
    ["--agents", "qlearning"],
    ["--agents", "sarsa,sarsa"],
    ["--agents", "sarsa,nobody"],
    ["--agents"],
    [],
])
def test_bad_compare_arguments_are_refused_before_training(extra, capsys):
    assert main(["compare", *extra]) == 64
    assert capsys.readouterr().err.startswith("error: ")
