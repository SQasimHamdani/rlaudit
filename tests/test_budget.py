import pytest

from rlaudit.budget import seed_budget
from rlaudit.cli import main


def test_seed_count_matches_the_hand_calculation():
    # sd of five 1s and five -1s (ddof=1) is 1.0541; (2.8016 * 1.0541 / 0.5) ** 2 = 34.9
    estimate = seed_budget([1.0, -1.0] * 5, 0.5)
    assert estimate["seeds"] == 35
    low, high = estimate["seeds_range"]
    assert 10 <= low <= 35 <= high


def test_never_below_the_minimum_for_a_verdict():
    assert seed_budget([0.1, -0.1] * 5, 100.0)["seeds"] == 10


def test_no_variation_gives_no_estimate():
    estimate = seed_budget([2.0] * 10, 0.5)
    assert estimate["seeds"] is None and estimate["seeds_range"] is None


def test_budget_command_reports_each_environment(capsys):
    assert main(["budget", "--agents", "qlearning,sarsa", "--difference", "0.02", "--envs", "corridor"]) == 0
    out = capsys.readouterr().out
    assert "| corridor |" in out and "qlearning" in out and "80%" in out
    assert out.isascii()


@pytest.mark.parametrize("extra", [
    ["--agents", "qlearning", "--difference", "1"],
    ["--agents", "qlearning,qlearning", "--difference", "1"],
    ["--agents", "qlearning,nobody", "--difference", "1"],
    ["--agents", "qlearning,sarsa", "--difference", "0"],
    ["--agents", "qlearning,sarsa", "--difference", "nan"],
    ["--agents", "qlearning,sarsa"],
    ["--agents", "qlearning,sarsa", "--difference", "1", "--pilot", "5"],
])
def test_bad_budget_arguments_are_refused_before_training(extra, capsys):
    assert main(["budget", *extra]) == 64
    assert capsys.readouterr().err.startswith("error: ")


def test_a_tiny_difference_does_not_overflow():
    assert seed_budget([1.0, -1.0] * 5, 1e-300)["seeds"] == 1_000_000_000


def test_the_range_is_not_called_a_95_percent_interval():
    from rlaudit.budget import render_budget

    text = render_budget({"corridor": seed_budget([1.0, -1.0] * 5, 0.5)}, "a", "b", 0.5, 10)
    assert "Likely range" in text and "Range [95%]" not in text
