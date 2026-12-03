import numpy as np
import pytest

from rlaudit.agents import AGENTS, HYPERPARAMETERS, QLearning, Random, Sarsa
from rlaudit.envs import Corridor


def rng(seed=0):
    return np.random.default_rng(seed)


def test_registry_and_fixed_hyperparameters():
    assert set(AGENTS) == {"random", "qlearning", "sarsa"}
    assert HYPERPARAMETERS == {"alpha": 0.1, "gamma": 0.99, "epsilon": 0.1}
    for make in AGENTS.values():
        assert 0 <= make(5, 3, rng()).act(0) < 3


def test_q_learning_single_update_by_hand():
    agent = QLearning(4, 2, rng())
    agent.update(0, 1, 1.0, 2, None, False)
    assert agent.q[0, 1] == pytest.approx(0.1)


def test_q_learning_bootstraps_from_the_best_next_action():
    agent = QLearning(4, 2, rng())
    agent.q[2] = [0.5, 2.0]
    agent.update(0, 0, 0.0, 2, 0, False)
    assert agent.q[0, 0] == pytest.approx(0.1 * 0.99 * 2.0)


def test_sarsa_bootstraps_from_the_action_actually_taken_next():
    agent = Sarsa(4, 2, rng())
    agent.q[2] = [0.5, 2.0]
    agent.update(0, 0, 0.0, 2, 0, False)
    assert agent.q[0, 0] == pytest.approx(0.1 * 0.99 * 0.5)


@pytest.mark.parametrize("cls", [QLearning, Sarsa])
def test_a_finished_episode_does_not_bootstrap(cls):
    agent = cls(4, 2, rng())
    agent.q[2] = [5.0, 5.0]
    agent.update(0, 0, 1.0, 2, None, True)
    assert agent.q[0, 0] == pytest.approx(0.1)


def test_sarsa_needs_the_next_action_while_the_episode_runs():
    with pytest.raises(ValueError):
        Sarsa(4, 2, rng()).update(0, 0, 0.0, 1, None, False)


@pytest.mark.parametrize("cls", [QLearning, Sarsa])
def test_greedy_choice_takes_the_best_and_breaks_ties_low(cls):
    agent = cls(3, 4, rng())
    assert agent.act(0, greedy=True) == 0
    agent.q[1] = [0.0, 3.0, 1.0, 3.0]
    assert {agent.act(1, greedy=True) for _ in range(50)} == {1}


def test_training_explores_all_actions_when_values_are_tied():
    agent = QLearning(1, 4, rng())
    assert {agent.act(0) for _ in range(200)} == {0, 1, 2, 3}


def test_training_is_mostly_greedy():
    agent = QLearning(1, 4, rng())
    agent.q[0, 2] = 1.0
    chosen = [agent.act(0) for _ in range(2000)]
    assert 0.88 < chosen.count(2) / len(chosen) < 0.96  # 1 - 0.1 + 0.1 / 4 = 0.925


def test_random_agent_ignores_what_it_is_told():
    first, second = Random(2, 3, rng(5)), Random(2, 3, rng(5))
    second.update(0, 1, 100.0, 1, None, True)
    assert [first.act(0) for _ in range(30)] == [second.act(0, greedy=True) for _ in range(30)]


@pytest.mark.parametrize("name", ["random", "qlearning", "sarsa"])
def test_same_seed_gives_the_same_actions(name):
    a, b = AGENTS[name](3, 4, rng(9)), AGENTS[name](3, 4, rng(9))
    assert [a.act(1) for _ in range(100)] == [b.act(1) for _ in range(100)]


@pytest.mark.parametrize("cls", [QLearning, Sarsa])
def test_agent_learns_to_walk_to_the_goal_in_a_corridor_without_slips(cls):
    env, env_rng, agent = Corridor(slip=0.0), rng(1), cls(7, 2, rng(2))
    for _ in range(500):
        state, done = env.reset(env_rng), False
        action = agent.act(state)
        while not done:
            next_state, reward, done = env.step(action)
            next_action = None if done else agent.act(next_state)
            agent.update(state, action, reward, next_state, next_action, done)
            state, action = next_state, next_action
    assert [agent.act(s, greedy=True) for s in (3, 4, 5)] == [1, 1, 1]
