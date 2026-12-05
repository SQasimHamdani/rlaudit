import numpy as np
import pytest

from rlaudit.stats import (
    bootstrap_ci,
    iqm,
    paired_difference_ci,
    probability_of_improvement,
    verdict,
)

ONE_TO_THIRTY = list(range(1, 31))


def test_iqm_is_the_mean_of_the_middle_half():
    assert iqm([8, 1, 7, 2, 6, 3, 5, 4]) == 4.5
    assert iqm([5, 5, 5]) == 5
    assert iqm([0, 10, 10, 1000]) == 10  # one value trimmed from each end
    assert iqm([2, 4]) == 3  # too few to trim


def test_probability_of_improvement_by_hand():
    assert probability_of_improvement([1, 2], [1.5]) == 0.5
    assert probability_of_improvement([1, 1], [1, 1]) == 0.5  # ties count half
    assert probability_of_improvement([3, 4], [1, 2]) == 1.0
    assert probability_of_improvement([1], [2, 3]) == 0.0


def test_bootstrap_interval_is_seeded_and_brackets_the_mean():
    low, high = bootstrap_ci(ONE_TO_THIRTY)
    assert (low, high) == bootstrap_ci(ONE_TO_THIRTY)
    assert (low, high) != bootstrap_ci(ONE_TO_THIRTY, seed=1)
    assert 1 <= low < np.mean(ONE_TO_THIRTY) < high <= 30


def test_bootstrap_interval_of_constant_data_has_no_width():
    assert bootstrap_ci([3.0] * 10) == (3.0, 3.0)


def test_bootstrap_accepts_another_statistic():
    low, high = bootstrap_ci([0, 10, 10, 10, 10, 1000], statistic=iqm, n_resamples=500)
    assert low <= 10 <= high


def test_wider_level_gives_a_wider_interval():
    narrow = bootstrap_ci(ONE_TO_THIRTY, level=0.5)
    wide = bootstrap_ci(ONE_TO_THIRTY, level=0.99)
    assert wide[0] < narrow[0] and wide[1] > narrow[1]


def test_paired_difference_uses_the_pairs():
    a = [value + 2.0 for value in ONE_TO_THIRTY]
    assert paired_difference_ci(a, ONE_TO_THIRTY) == (2.0, 2.0)


def test_paired_difference_needs_equal_lengths():
    with pytest.raises(ValueError):
        paired_difference_ci([1, 2, 3], [1, 2])


@pytest.mark.parametrize(
    "call",
    [
        lambda: iqm([]),
        lambda: bootstrap_ci([]),
        lambda: paired_difference_ci([], []),
        lambda: probability_of_improvement([], [1]),
        lambda: bootstrap_ci([1.0, float("nan")]),
    ],
)
def test_empty_or_invalid_scores_are_an_error(call):
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize(
    "low, high, seeds, words",
    [
        (0.1, 0.9, 30, "shown"),
        (-0.2, 0.4, 30, "not shown"),
        (-0.9, -0.1, 30, "worse than random: shown"),
        (0.0, 0.0, 30, "not shown"),
        (0.0, 0.5, 30, "not shown"),
        (0.1, 0.9, 9, "not shown (too few seeds)"),
        (0.1, 0.9, 10, "shown"),
    ],
)
def test_verdict_wording(low, high, seeds, words):
    assert verdict(low, high, seeds) == words
