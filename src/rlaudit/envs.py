"""Three tiny environments. Randomness comes only from the generator passed to ``reset``."""
from typing import Callable, Protocol

import numpy as np


class Env(Protocol):
    n_states: int
    n_actions: int
    max_steps: int

    def reset(self, rng: np.random.Generator) -> int: ...

    def step(self, action: int) -> tuple[int, float, bool]: ...


class _Base:
    """Shared episode bookkeeping: the step limit and the generator."""

    max_steps = 100
    n_actions = 2
    n_states = 0

    def __init__(self) -> None:
        self._rng: np.random.Generator | None = None
        self._steps = 0
        self._over = True
        self._state = 0

    def reset(self, rng: np.random.Generator) -> int:
        self._rng = rng
        self._steps = 0
        self._over = False
        self._state = self._start()
        return self._state

    def step(self, action: int) -> tuple[int, float, bool]:
        if self._over:
            raise RuntimeError("the episode is over: call reset() first")
        state, reward, terminal = self._move(int(action))
        self._state = state
        self._steps += 1
        self._over = terminal or self._steps >= self.max_steps
        return state, reward, self._over

    def _start(self) -> int:
        raise NotImplementedError

    def _move(self, action: int) -> tuple[int, float, bool]:
        raise NotImplementedError


class Corridor(_Base):
    """Seven cells in a row. Start in the middle; the right end pays +1, the left end pays nothing.

    Actions: 0 = left, 1 = right. With probability ``slip`` the action is reversed.
    """

    n_states = 7
    n_actions = 2
    max_steps = 50

    def __init__(self, slip: float = 0.2) -> None:
        super().__init__()
        self.slip = slip

    def _start(self) -> int:
        return 3

    def _move(self, action: int) -> tuple[int, float, bool]:
        if self.slip > 0 and self._rng.random() < self.slip:
            action = 1 - action
        state = self._state + (1 if action == 1 else -1)
        if state == 6:
            return state, 1.0, True
        return state, 0.0, state == 0


class _Grid(_Base):
    """A grid world where a state is ``row * columns + column``."""

    rows = 0
    columns = 0
    n_actions = 4
    # (row change, column change) for each action
    moves: tuple[tuple[int, int], ...] = ()

    def _shift(self, state: int, action: int) -> int:
        row, column = divmod(state, self.columns)
        d_row, d_column = self.moves[action]
        row = min(max(row + d_row, 0), self.rows - 1)
        column = min(max(column + d_column, 0), self.columns - 1)
        return row * self.columns + column


class CliffWalk(_Grid):
    """A 4 by 12 grid. Start bottom left, goal bottom right, cliff along the bottom between them.

    Actions: 0 = up, 1 = right, 2 = down, 3 = left. Every step costs 1. Stepping into the cliff
    costs 100 and sends the agent back to the start without ending the episode.
    """

    rows, columns = 4, 12
    n_states = 48
    max_steps = 100
    moves = ((-1, 0), (0, 1), (1, 0), (0, -1))
    START, GOAL = 36, 47
    CLIFF = frozenset(range(37, 47))

    def _start(self) -> int:
        return self.START

    def _move(self, action: int) -> tuple[int, float, bool]:
        state = self._shift(self._state, action)
        if state in self.CLIFF:
            return self.START, -100.0, False
        return state, -1.0, state == self.GOAL


class SlipperyGrid(_Grid):
    """A 4 by 4 frozen-lake style grid (S start, F floor, H hole, G goal).

        SFFF
        FHFH
        FFFH
        HFFG

    Actions: 0 = left, 1 = down, 2 = right, 3 = up. When ``slippery`` the agent moves in the chosen
    direction or one of the two sideways directions, each with probability 1/3. Reaching the goal
    pays +1; a hole ends the episode with nothing.
    """

    rows, columns = 4, 4
    n_states = 16
    max_steps = 100
    moves = ((0, -1), (1, 0), (0, 1), (-1, 0))
    HOLES = frozenset({5, 7, 11, 12})
    GOAL = 15

    def __init__(self, slippery: bool = True) -> None:
        super().__init__()
        self.slippery = slippery

    def _start(self) -> int:
        return 0

    def _move(self, action: int) -> tuple[int, float, bool]:
        if self.slippery:
            action = (action + int(self._rng.integers(3)) - 1) % 4
        state = self._shift(self._state, action)
        if state == self.GOAL:
            return state, 1.0, True
        return state, 0.0, state in self.HOLES


ENVIRONMENTS: dict[str, Callable[[], Env]] = {
    "corridor": Corridor,
    "cliffwalk": CliffWalk,
    "slipperygrid": SlipperyGrid,
}
