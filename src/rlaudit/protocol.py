"""Train once per seed, evaluate on separate random numbers, compare with the random baseline."""
from typing import Callable

import numpy as np

from .agents import AGENTS, HYPERPARAMETERS, Agent, AgentError
from .envs import ENVIRONMENTS, Env
from .stats import (
    MIN_SEEDS,
    bootstrap_ci,
    iqm,
    paired_difference_ci,
    probability_of_improvement,
    verdict,
)

TRAIN_EPISODES = {"corridor": 300, "cliffwalk": 500, "slipperygrid": 3000}
EVAL_EPISODES = 100
BASELINE = "random"


def _streams(seed: int, phase: int) -> tuple[np.random.Generator, np.random.Generator]:
    """Generators for the environment and the agent; phase 0 is training, 1 is evaluation."""
    sequence = np.random.SeedSequence(seed).spawn(2)[phase]
    env_rng, agent_rng = (np.random.default_rng(child) for child in sequence.spawn(2))
    return env_rng, agent_rng


def _choose(agent: Agent, state: int, greedy: bool, n_actions: int) -> int:
    action = agent.act(state, greedy=greedy)
    if type(action) is int and 0 <= action < n_actions:  # the usual case, kept cheap
        return action
    if isinstance(action, bool) or not isinstance(action, (int, np.integer)) or not 0 <= action < n_actions:
        raise AgentError(f"act() returned {action!r}; it must return a whole number from 0 to {n_actions - 1}")
    return int(action)


def _episode(env: Env, env_rng: np.random.Generator, agent: Agent, training: bool) -> float:
    state, done, total = env.reset(env_rng), False, 0.0
    action = _choose(agent, state, not training, env.n_actions)
    while not done:
        next_state, reward, done = env.step(action)
        total += reward
        next_action = None if done else _choose(agent, next_state, not training, env.n_actions)
        if training:
            agent.update(state, action, reward, next_state, next_action, done)
        state, action = next_state, next_action
    return total


def train(env_name: str, agent_name: str, seed: int, registry=AGENTS) -> Agent:
    env = ENVIRONMENTS[env_name]()
    env_rng, agent_rng = _streams(seed, 0)
    agent = registry[agent_name](env.n_states, env.n_actions, agent_rng)
    for _ in range(TRAIN_EPISODES[env_name]):
        _episode(env, env_rng, agent, training=True)
    return agent


def run_seed(env_name: str, agent_name: str, seed: int, eval_episodes: int = EVAL_EPISODES,
             registry=AGENTS) -> float:
    """Mean return of the trained, greedy policy over ``eval_episodes`` fresh episodes."""
    agent = train(env_name, agent_name, seed, registry)
    env = ENVIRONMENTS[env_name]()
    env_rng, eval_rng = _streams(seed, 1)
    try:
        agent.rng = eval_rng  # a fresh stream for evaluation; agents that forbid this keep their own
    except AttributeError:
        pass
    returns = [_episode(env, env_rng, agent, training=False) for _ in range(eval_episodes)]
    return float(np.mean(returns))


def _summary(scores: list[float]) -> dict:
    enough = len(scores) >= MIN_SEEDS
    return {
        "scores": scores,
        "mean": float(np.mean(scores)),
        "mean_ci": list(bootstrap_ci(scores)) if enough else None,
        "iqm": iqm(scores),
        "iqm_ci": list(bootstrap_ci(scores, statistic=iqm)) if enough else None,
    }


def _against_baseline(scores: list[float], baseline: list[float]) -> dict:
    seeds = len(scores)
    first, second = np.array(scores), np.array(baseline)
    difference = improvement = None
    if seeds >= MIN_SEEDS:
        difference = list(paired_difference_ci(first, second))

        # Resample whole seeds, so each pair of scores stays together.
        def resampled(picks: np.ndarray) -> float:
            index = picks.astype(int)
            return probability_of_improvement(first[index], second[index])

        improvement = list(bootstrap_ci(np.arange(seeds), statistic=resampled))
    return {
        "difference": float(np.mean(first - second)),
        "difference_ci": difference,
        "probability_of_improvement": probability_of_improvement(first, second),
        "probability_of_improvement_ci": improvement,
        "verdict": verdict(*(difference or (0.0, 0.0)), seeds),
    }


def _checked_seed(env_name: str, agent_name: str, seed: int, registry: dict) -> float:
    """Run one seed. A crash inside a custom agent becomes a one-line error that names it."""
    try:
        return run_seed(env_name, agent_name, seed, registry=registry)
    except AgentError as problem:
        raise AgentError(f"agent {agent_name!r}: {problem}") from None
    except Exception as problem:
        if registry[agent_name] is AGENTS.get(agent_name):
            raise
        text = " ".join(f"{type(problem).__name__}: {problem}".split())[:200]
        raise AgentError(f"agent {agent_name!r} failed on {env_name}, seed {seed}: {text}") from None


def run_audit(
    env_names: list[str],
    agent_names: list[str],
    seeds: int,
    progress: Callable[[str], None] = lambda message: None,
    registry: dict = AGENTS,
) -> dict:
    """Audit every agent on every environment with seeds ``0..seeds-1``.

    The random baseline is always run, listed first, and not judged against itself.
    """
    agents = [BASELINE] + [name for name in dict.fromkeys(agent_names) if name != BASELINE]
    environments = {}
    for env_name in dict.fromkeys(env_names):
        rows = {}
        for agent_name in agents:
            progress(f"running {agent_name} on {env_name} ({seeds} seeds)")
            scores = [_checked_seed(env_name, agent_name, seed, registry) for seed in range(seeds)]
            rows[agent_name] = _summary(scores)
            if agent_name != BASELINE:
                rows[agent_name].update(_against_baseline(scores, rows[BASELINE]["scores"]))
        environments[env_name] = rows
    return {
        "seeds": seeds,
        "eval_episodes": EVAL_EPISODES,
        "train_episodes": {name: TRAIN_EPISODES[name] for name in environments},
        "hyperparameters": dict(HYPERPARAMETERS),
        "custom_agents": [name for name in agents if registry[name] is not AGENTS.get(name)],
        "environments": environments,
    }
