# rlaudit: statistical verdicts for reinforcement-learning agents

[![CI](https://github.com/SQasimHamdani/rlaudit/actions/workflows/ci.yml/badge.svg)](https://github.com/SQasimHamdani/rlaudit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

**rlaudit asks one question of a reinforcement-learning agent: did it learn, or did it get lucky?**
It trains simple agents on tiny environments across many random seeds, then reports whether each one
beats a random player, with a confidence interval instead of a single lucky number. It runs on a
laptop CPU, with NumPy as its only dependency.

> **Status: early.** The `rlaudit run` command works; there is no release yet.

## Vision

A single training run of a reinforcement-learning agent is noisy. Change the random seed and a
"working" agent can fail, or a poor one can look good. Statistics tools such as
[rliable](https://github.com/google-research/rliable) already show how to report results honestly,
but they analyse results you already have.

rlaudit is for people who want to go from nothing to an honest verdict in minutes: students learning
how much seeds matter, and anyone who wants a quick, repeatable sanity check of a simple agent.

Good looks like: one command, a short report, every number shown with its uncertainty, and the same
seeds always giving the same report.

What it will **not** do: train deep networks or use a GPU, say an agent "learned" or is "good", give
trading or any other advice, or rank agents on a leaderboard.

## Quick start

```bash
git clone https://github.com/SQasimHamdani/rlaudit.git
cd rlaudit
pip install -e ".[dev]"
rlaudit run
```

The default run (3 environments, 3 agents, 30 seeds) takes a few minutes on a CPU. For a quick
look:

```bash
rlaudit list
rlaudit run --seeds 10 --envs corridor
rlaudit run --agents qlearning --json result.json --csv scores.csv
```

The report is printed as a Markdown table and progress goes to standard error. The same arguments
give the same report with the same Python and NumPy versions. Invalid input exits with code 64.

Requires Python 3.12 or newer.

## How it works

For each environment and agent, rlaudit:

1. Trains the agent for a fixed number of episodes, once per seed (30 by default).
2. Evaluates the trained, greedy policy on separate episodes that use different random numbers.
3. Reports the mean, a robust average (interquartile mean) and a 95% bootstrap interval of those
   scores, and compares each agent with a random player.

The verdict is worded carefully: **shown** only when the 95% interval of the difference from random
excludes zero, otherwise **not shown**, which is not the same as "equal". With fewer than 10 seeds no
interval or verdict is given.

How far to trust a verdict: in a simulation with no real difference, a verdict still appeared about
10% of the time with 10 seeds and 6% with 30, against an intended 5%. Each verdict stands alone,
with no correction for multiple comparisons, and the default run makes six of them. An interval
marked `*` has no width (for example, every seed scored the same); that is not certainty.

## Agents and settings

| Name | What it does |
|---|---|
| `random` | Picks actions uniformly at random. The baseline. |
| `qlearning` | Tabular Q-learning. |
| `sarsa` | Tabular SARSA. |

The learners use the same settings in every environment, fixed before any results were looked at:
learning rate `alpha = 0.1`, discount `gamma = 0.99`, exploration `epsilon = 0.1`. While training,
ties between equal values are broken at random; during evaluation the lowest-numbered best action is
taken. An episode that hits the step limit is treated as finished.

## Roadmap

- [x] Project set-up and continuous integration
- [x] Three tiny environments (corridor, cliff walk, slippery grid)
- [x] Random, Q-learning and SARSA agents with fixed, documented settings
- [x] Statistics: interquartile mean, bootstrap intervals, probability of improvement, verdict
- [x] The audit command and report (`rlaudit run`)
- [ ] First release
- [ ] Bring your own agent
- [ ] Estimate how many seeds a claimed difference needs

## Limits

- Tabular agents on toy tasks say nothing about deep reinforcement learning on real problems.
- A bootstrap over 30 seeds is approximate.
- "Not shown" means the data did not settle the question.
- Nothing here is advice of any kind.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Be respectful: [Code of Conduct](CODE_OF_CONDUCT.md).

## Licence

[MIT](LICENSE)
