import csv
import io
import json

import pytest

from rlaudit.protocol import run_audit
from rlaudit.report import render_markdown, to_csv, to_json


@pytest.fixture(scope="module")
def result():
    return run_audit(["corridor"], ["qlearning"], 6)


def test_markdown_has_a_row_per_agent_and_states_limits(result):
    text = render_markdown(result)
    assert "| corridor | random |" in text
    assert "| corridor | qlearning |" in text
    assert "6 seeds" in text
    assert "Limits:" in text


def test_text_outputs_are_ascii_and_never_claim_learning(result):
    for text in (render_markdown(result), to_csv(result), to_json(result)):
        assert text.isascii()
        assert "learned" not in text.lower()


def test_csv_has_one_line_per_seed(result):
    rows = list(csv.DictReader(io.StringIO(to_csv(result))))
    assert len(rows) == 12
    assert rows[0]["environment"] == "corridor"
    assert float(rows[0]["score"]) == result["environments"]["corridor"]["random"]["scores"][0]


def test_json_records_the_settings(result):
    data = json.loads(to_json(result))
    assert data["seeds"] == 6
    assert data["hyperparameters"]["gamma"] == 0.99
    assert data["train_episodes"] == {"corridor": 300}


def _row(interval):
    row = {"mean": 1.0, "mean_ci": interval, "iqm": 1.0, "iqm_ci": interval, "scores": [1.0] * 10}
    return {"seeds": 10, "eval_episodes": 100, "environments": {"corridor": {"random": row}}}


def test_an_interval_without_width_is_marked_and_explained():
    text = render_markdown(_row([1.0, 1.0]))
    assert "1.000 [1.000, 1.000]*" in text
    assert "* every resample gave the same value" in text


def test_an_interval_with_width_is_not_marked():
    text = render_markdown(_row([0.5, 1.5]))
    assert "]*" not in text and "* every resample" not in text


def test_report_says_verdicts_are_not_corrected_for_multiple_comparisons(result):
    assert "no correction for multiple comparisons" in render_markdown(result)


def test_one_seed_is_not_called_seeds():
    data = _row([1.0, 1.0])
    data["seeds"] = 1
    assert "1 seed," in render_markdown(data) and "1 seeds" not in render_markdown(data)


def test_the_header_does_not_promise_intervals_that_are_not_there():
    data = _row(None)
    data["seeds"] = 3
    text = render_markdown(data)
    assert "Intervals are 95%" not in text.splitlines()[0]
    assert "too few seeds" in text.splitlines()[0].lower()


def test_the_header_still_describes_intervals_when_they_exist():
    assert "Intervals are 95%" in render_markdown(_row([0.5, 1.5])).splitlines()[0]
