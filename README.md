# rlaudit: statistical verdicts for reinforcement-learning agents

[![CI](https://github.com/SQasimHamdani/rlaudit/actions/workflows/ci.yml/badge.svg)](https://github.com/SQasimHamdani/rlaudit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

**rlaudit asks one question of a reinforcement-learning agent: did it learn, or did it get lucky?**
It trains simple agents on tiny environments across many random seeds, then reports whether each one
beats a random player, with a confidence interval instead of a single lucky number. It runs on a
laptop CPU, with NumPy as its only dependency.

> **Status: early.** Version 0.4.0 audits the three built-in agents, or your own, on three toy environments, estimates how many seeds a claimed difference needs, and compares two agents on the same seeds.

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

The default run (3 environments, 3 agents, 30 seeds) takes about 4 to 5 minutes on a laptop CPU. For a quick
look:

```bash
rlaudit list
rlaudit run --seeds 10 --envs corridor
rlaudit run --agents qlearning --json result.json --csv scores.csv
```

The report is printed as a Markdown table and progress goes to standard error. The same arguments
give the same report with the same Python and NumPy versions. Invalid input exits with code 64.

## Your own agent

Write a Python file that defines `AGENTS = {"name": factory}`. A factory is called as
`factory(n_states, n_actions, rng)` and returns an object with `act(state, greedy=False)`, which must
return a whole number from 0 to `n_actions - 1`, and `update(state, action, reward, next_state,
next_action, done)`. See [examples/optimistic_q.py](examples/optimistic_q.py).

```bash
rlaudit run --agent-file examples/optimistic_q.py --agents optimisticq --envs corridor
```

Your agent is compared with the same random baseline, on the same seeds, in the same way. Things to know:

- The file is run with your permissions. Only load code you trust.
- Names are lower-case letters, digits, `-` and `_`, and cannot reuse a built-in name.
- Use only the `rng` you are given if you want the same report every time.
- `greedy=True` is used for evaluation and should not explore.
- The fixed settings above apply to the built-in agents only. The report says so when a file is used.
- A crash or an invalid action ends the run with one error line and exit code 1.

Requires Python 3.12 or newer.

## Is one agent better than another?

`run` compares each agent with a random player. To compare two agents with each other, on the same
seeds:

```bash
rlaudit compare --agents qlearning,sarsa --seeds 30
```

Both agents are trained on seeds 0 to 29 of each environment, and the scores are compared seed by seed.
The verdict names the better agent only when the 95% interval of the difference excludes zero. The full
output, unedited (it took 7 minutes 37 seconds on a Windows laptop CPU with Python 3.12):

| Environment | qlearning mean | sarsa mean | Difference [95%] | P(qlearning beats sarsa) [95%] | Verdict |
|---|---|---|---|---|---|
| corridor | 0.985 | 0.984 | 0.002 [0.000, 0.005] | 0.520 [0.500, 0.567] | not shown |
| cliffwalk | -13.000 | -20.667 | 7.667 [2.000, 16.167] | 1.000 [1.000, 1.000]* | qlearning better: shown |
| slipperygrid | 0.702 | 0.661 | 0.041 [-0.013, 0.108] | 0.597 [0.476, 0.715] | not shown |

"Not shown" is not "equal": on the slippery grid the data simply did not settle it with 30 seeds
(`rlaudit budget` estimates how many it would take). The `*` marks an interval with no width.
`--agent-file` works here too, so you can compare your own agent with a built-in one. `--json FILE`
saves the full result.

## How many seeds do I need?

If you expect one agent to beat another by some amount, `budget` estimates how many seeds it takes to
show it:

```bash
rlaudit budget --agents qlearning,sarsa --difference 0.02 --envs corridor,slipperygrid
```

It trains both agents on a small pilot (10 seeds by default, not the seeds `run` uses), measures how
much their difference varies from seed to seed, and estimates the number of seeds that give an 80%
chance that a 95% interval of the difference excludes zero:

| Environment | Pilot difference | Pilot spread (sd) | Seeds needed | Likely range |
|---|---|---|---|---|
| corridor | -0.001 | 0.003 | 10 | 10 to 10 |
| slipperygrid | 0.019 | 0.067 | 88 | 32 to 137 |

The range is wide because ten seeds only give a rough idea of the spread, and it is not a 95% interval:
in a simulation with 10 pilot seeds it held the true number about 80% of the time (the estimate itself
gave about 80% power, as intended). This is a normal approximation, not a promise. Test the two agents against each other with `rlaudit compare`.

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

## Example output

The full output of `rlaudit run`, unedited. It took 275 seconds on a Windows laptop CPU with Python
3.12; other machines will differ.

rlaudit: 30 seeds, 100 evaluation episodes each. Intervals are 95% bootstrap intervals over seeds.

| Environment | Agent | Mean return [95%] | IQM [95%] | Difference from random [95%] | P(beats random) [95%] | Verdict |
|---|---|---|---|---|---|---|
| corridor | random | 0.493 [0.478, 0.508] | 0.491 [0.471, 0.510] | - | - | (baseline) |
| corridor | qlearning | 0.985 [0.981, 0.990] | 0.986 [0.982, 0.991] | 0.492 [0.477, 0.507] | 1.000 [1.000, 1.000]* | shown |
| corridor | sarsa | 0.984 [0.978, 0.989] | 0.986 [0.981, 0.991] | 0.491 [0.475, 0.506] | 1.000 [1.000, 1.000]* | shown |
| cliffwalk | random | -1076.786 [-1096.422, -1057.008] | -1074.947 [-1097.834, -1055.648] | - | - | (baseline) |
| cliffwalk | qlearning | -13.000 [-13.000, -13.000]* | -13.000 [-13.000, -13.000]* | 1063.786 [1044.008, 1083.422] | 1.000 [1.000, 1.000]* | shown |
| cliffwalk | sarsa | -20.667 [-29.167, -15.000] | -15.000 [-15.000, -15.000]* | 1056.120 [1036.818, 1076.086] | 1.000 [1.000, 1.000]* | shown |
| slipperygrid | random | 0.014 [0.010, 0.018] | 0.012 [0.009, 0.016] | - | - | (baseline) |
| slipperygrid | qlearning | 0.702 [0.670, 0.730] | 0.723 [0.691, 0.744] | 0.688 [0.655, 0.717] | 1.000 [1.000, 1.000]* | shown |
| slipperygrid | sarsa | 0.661 [0.601, 0.705] | 0.695 [0.657, 0.724] | 0.647 [0.588, 0.691] | 0.969 [0.905, 1.000] | shown |

* every resample gave the same value, so the interval has no width. It describes these seeds only and is not certainty.

Limits: tabular agents on toy tasks say nothing about deep reinforcement learning; a bootstrap over seeds is approximate; "not shown" means the data did not settle the question, not that two agents are equal. Each verdict is at 95% on its own, with no correction for multiple comparisons, and with few seeds a verdict appears more often than that suggests.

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
- [x] First release
- [x] Bring your own agent
- [x] Compare two agents with each other
- [x] Estimate how many seeds a claimed difference needs

## Limits

- Tabular agents on toy tasks say nothing about deep reinforcement learning on real problems.
- A bootstrap over 30 seeds is approximate.
- "Not shown" means the data did not settle the question.
- Nothing here is advice of any kind.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Be respectful: [Code of Conduct](CODE_OF_CONDUCT.md).

## Licence

[MIT](LICENSE)
