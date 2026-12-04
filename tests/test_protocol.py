import numpy as np

from rlaudit.protocol import TRAIN_EPISODES, run_audit, run_seed, train
from rlaudit.report import to_json


def test_every_environment_has_a_training_budget():
    assert TRAIN_EPISODES == {"corridor": 300, "cliffwalk": 500, "slipperygrid": 3000}


def test_a_seed_gives_the_same_score_every_time():
    assert run_seed("corridor", "qlearning", 3) == run_seed("corridor", "qlearning", 3)
    scores = {run_seed("corridor", "random", seed) for seed in range(5)}
    assert len(scores) > 1


def test_training_depends_only_on_the_seed():
    first, second = train("corridor", "sarsa", 4), train("corridor", "sarsa", 4)
    assert np.array_equal(first.q, second.q)
    assert not np.array_equal(first.q, train("corridor", "sarsa", 5).q)


def test_q_learning_is_shown_to_beat_random_in_the_corridor():
    result = run_audit(["corridor"], ["qlearning"], 30)
    rows = result["environments"]["corridor"]
    assert rows["qlearning"]["verdict"] == "shown"
    assert rows["qlearning"]["difference_ci"][0] > 0
    # the baseline is always run, and is not judged against itself
    assert list(rows) == ["random", "qlearning"]
    assert "verdict" not in rows["random"]
    assert len(rows["random"]["scores"]) == 30


def test_too_few_seeds_give_no_intervals_and_no_verdict():
    row = run_audit(["corridor"], ["qlearning"], 4)["environments"]["corridor"]["qlearning"]
    assert row["verdict"] == "not shown (too few seeds)"
    assert row["mean_ci"] is row["iqm_ci"] is row["difference_ci"] is None
    assert row["probability_of_improvement_ci"] is None


def test_identical_runs_give_identical_json():
    arguments = (["corridor"], ["qlearning", "sarsa"], 6)
    assert to_json(run_audit(*arguments)) == to_json(run_audit(*arguments))
