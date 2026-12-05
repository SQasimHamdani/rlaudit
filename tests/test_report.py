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
