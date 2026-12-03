"""A random baseline and two tabular learners. Settings are fixed for every environment."""
from typing import Callable, Protocol

import numpy as np

# Chosen before looking at any results, and the same everywhere: tuning per environment would make
# the comparison unfair.
HYPERPARAMETERS = {"alpha": 0.1, "gamma": 0.99, "epsilon": 0.1}


class Agent(Protocol):
    def act(self, state: int, greedy: bool = False) -> int: ...

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        next_action: int | None,
        done: bool,
    ) -> None: ...


class Random:
    """Picks every action uniformly at random and never learns."""

    def __init__(self, n_states: int, n_actions: int, rng: np.random.Generator) -> None:
        self.n_actions = n_actions
        self.rng = rng

    def act(self, state: int, greedy: bool = False) -> int:
        return int(self.rng.integers(self.n_actions))

    def update(self, state, action, reward, next_state, next_action, done) -> None:
        pass


class _Tabular:
    """A table of action values, with epsilon-greedy choice while training."""

    def __init__(self, n_states: int, n_actions: int, rng: np.random.Generator) -> None:
        self.q = np.zeros((n_states, n_actions))
        self.n_actions = n_actions
        self.rng = rng

    def act(self, state: int, greedy: bool = False) -> int:
        values = self.q[state]
        if greedy:
            return int(np.argmax(values))  # ties go to the lowest action
        if self.rng.random() < HYPERPARAMETERS["epsilon"]:
            return int(self.rng.integers(self.n_actions))
        # While training, ties are broken at random so an untrained table still explores.
        return int(self.rng.choice(np.flatnonzero(values == values.max())))

    def _move_towards(self, state: int, action: int, target: float) -> None:
        self.q[state, action] += HYPERPARAMETERS["alpha"] * (target - self.q[state, action])


class QLearning(_Tabular):
    """Off-policy: learns from the best action available in the next state."""

    def update(self, state, action, reward, next_state, next_action, done) -> None:
        future = 0.0 if done else float(self.q[next_state].max())
        self._move_towards(state, action, reward + HYPERPARAMETERS["gamma"] * future)


class Sarsa(_Tabular):
    """On-policy: learns from the action it will actually take in the next state."""

    def update(self, state, action, reward, next_state, next_action, done) -> None:
        if done:
            future = 0.0
        elif next_action is None:
            raise ValueError("SARSA needs the next action while the episode is running")
        else:
            future = float(self.q[next_state, next_action])
        self._move_towards(state, action, reward + HYPERPARAMETERS["gamma"] * future)


AGENTS: dict[str, Callable[[int, int, np.random.Generator], Agent]] = {
    "random": Random,
    "qlearning": QLearning,
    "sarsa": Sarsa,
}
