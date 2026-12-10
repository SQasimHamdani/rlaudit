"""An example agent file: Q-learning that starts from optimistic values.

Run it with:  rlaudit run --agent-file examples/optimistic_q.py --agents optimisticq
"""
import numpy as np


class OptimisticQ:
    def __init__(self, n_states, n_actions, rng):
        self.q = np.ones((n_states, n_actions))  # optimistic start makes it try every action
        self.n_actions = n_actions
        self.rng = rng

    def act(self, state, greedy=False):
        values = self.q[state]
        return int(np.argmax(values))  # ties go to the lowest action

    def update(self, state, action, reward, next_state, next_action, done):
        future = 0.0 if done else float(self.q[next_state].max())
        self.q[state, action] += 0.1 * (reward + 0.99 * future - self.q[state, action])


AGENTS = {"optimisticq": OptimisticQ}
