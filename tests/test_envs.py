import numpy as np
import pytest

from rlaudit.envs import ENVIRONMENTS, CliffWalk, Corridor, SlipperyGrid


def rng(seed=0):
    return np.random.default_rng(seed)


def play(env, actions, seed=0):
    state = env.reset(rng(seed))
    trail = [(state, 0.0, False)]
    for action in actions:
        trail.append(env.step(action))
        if trail[-1][2]:
            break
    return trail


def test_registry_has_the_three_environments():
    assert set(ENVIRONMENTS) == {"corridor", "cliffwalk", "slipperygrid"}
    for make in ENVIRONMENTS.values():
        env = make()
        assert env.n_states > 0 and env.n_actions > 0 and env.max_steps > 0


def test_corridor_right_reaches_the_goal_with_reward_one():
    trail = play(Corridor(slip=0.0), [1, 1, 1])
    assert trail[0][0] == 3
    assert trail[-1] == (6, 1.0, True)
    assert all(not step[2] for step in trail[:-1])


def test_corridor_left_ends_with_no_reward():
    assert play(Corridor(slip=0.0), [0, 0, 0])[-1] == (0, 0.0, True)


def test_corridor_slip_is_seeded():
    actions = [1, 0, 1, 1, 0, 1]
    assert play(Corridor(slip=0.5), actions, seed=4) == play(Corridor(slip=0.5), actions, seed=4)
    results = {tuple(play(Corridor(slip=0.5), actions, seed=s)[-1]) for s in range(20)}
    assert len(results) > 1


def test_cliffwalk_start_and_cliff():
    env = CliffWalk()
    assert env.reset(rng()) == 36
    assert env.step(1) == (36, -100.0, False)  # right from the start is the cliff: back to the start


def test_cliffwalk_goal_ends_the_episode():
    trail = play(CliffWalk(), [0] + [1] * 11 + [2])
    assert trail[-1] == (47, -1.0, True)
    assert all(not step[2] for step in trail[:-1])


def test_slipperygrid_hole_and_goal_without_slip():
    assert play(SlipperyGrid(slippery=False), [1, 1, 1])[-1] == (12, 0.0, True)  # hole at row 3, column 0
    assert play(SlipperyGrid(slippery=False), [1, 1, 2, 2, 1, 2])[-1] == (15, 1.0, True)


def test_slipperygrid_slip_is_seeded_and_varies():
    actions = [2, 1, 2, 1, 2, 1]
    assert play(SlipperyGrid(), actions, seed=7) == play(SlipperyGrid(), actions, seed=7)
    assert len({tuple(play(SlipperyGrid(), actions, seed=s)[-1]) for s in range(30)}) > 1


@pytest.mark.parametrize(
    "env, back_and_forth",
    [
        (Corridor(slip=0.0), [1, 0]),
        (CliffWalk(), [0, 2]),
        (SlipperyGrid(slippery=False), [2, 0]),
    ],
)
def test_episode_ends_after_max_steps(env, back_and_forth):
    env.reset(rng())
    for index in range(env.max_steps):
        state, reward, done = env.step(back_and_forth[index % 2])
        assert done == (index == env.max_steps - 1)


def test_stepping_after_the_end_is_an_error():
    env = Corridor(slip=0.0)
    env.reset(rng())
    for _ in range(3):
        env.step(1)
    with pytest.raises(RuntimeError):
        env.step(1)
    env.reset(rng())
    env.step(1)  # a new episode works again


def test_states_and_actions_stay_in_range():
    for make in ENVIRONMENTS.values():
        env = make()
        generator = rng(1)
        state = env.reset(generator)
        for _ in range(env.max_steps):
            assert 0 <= state < env.n_states
            state, reward, done = env.step(int(generator.integers(env.n_actions)))
            if done:
                break
