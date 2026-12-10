"""A random baseline and two tabular learners. Settings are fixed for every environment."""
import importlib.util
import re
import sys
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

# Chosen before looking at any results, and the same everywhere: tuning per environment would make
# the comparison unfair.
HYPERPARAMETERS = {"alpha": 0.1, "gamma": 0.99, "epsilon": 0.1}

_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,30}$")


class AgentError(Exception):
    """A problem with an agent file or with what a custom agent did. The message is one line."""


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


def load_agent_file(path, taken):
    """Run a Python file and return the ``AGENTS`` it defines: ``{name: factory}``.

    ``taken`` holds names that cannot be reused. The file is executed with your permissions.
    """
    path = Path(path)
    if not path.is_file():
        raise AgentError(f"agent file not found: {path}")
    spec = importlib.util.spec_from_file_location("rlaudit_user_agents", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses and pickling look the module up by name
    sys.path.insert(0, str(path.resolve().parent))  # so the file can import helpers next to it
    try:
        spec.loader.exec_module(module)
    except Exception as problem:  # the file is user code: report, do not crash
        text = " ".join(f"{type(problem).__name__}: {problem}".split())[:200]
        raise AgentError(f"cannot load {path.name}: {text}") from None
    finally:
        sys.path.remove(str(path.resolve().parent))
    found = getattr(module, "AGENTS", None)
    if not isinstance(found, dict) or not found:
        raise AgentError(f"{path.name} must define AGENTS = {{\"name\": factory}}")
    for name, factory in found.items():
        if not isinstance(name, str) or not _NAME.match(name):
            raise AgentError(f"{path.name}: agent names are lower-case letters, digits, - and _ (got {name!r})")
        if name in taken:
            raise AgentError(f"{path.name}: the name {name!r} is already taken")
        if not callable(factory):
            raise AgentError(f"{path.name}: {name!r} must be a function or class taking (n_states, n_actions, rng)")
    return dict(found)
