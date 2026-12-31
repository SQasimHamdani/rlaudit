# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.4.1] - 2026-12-31
### Fixed
- `rlaudit run --json FILE` (or `--csv FILE`, or `compare --json FILE`) with FILE being one of the `--agent-file`
  files replaced your agent's source with the results after the whole training run, and reported success. It is now
  refused before anything runs, however the path is spelled.
- `--agents ,` said `choose from ` followed by nothing; it now asks for at least one agent name.

## [0.4.0] - 2026-12-20
### Added
- `rlaudit compare` tests two agents against each other on the same seeds, with a paired interval and a verdict
  that names the better agent only when the interval excludes zero.

## [0.3.0] - 2026-12-19
### Fixed
- The `budget` range was labelled 95% but covered the true seed count about 80% of the time in simulation; it is now
  called a likely range and the limit is stated.
### Added
- `rlaudit budget` estimates how many seeds are needed to show a claimed difference between two agents,
  from a small pilot, with a range.

## [0.2.0] - 2026-12-12
### Added
- `--agent-file` audits your own agent from a Python file, against the same random baseline and seeds.
  An example is in `examples/`. Invalid actions and crashes in an agent give one error line (#17, #19).

### Fixed
- `--json` and `--csv` naming the same file is refused, and output files are checked before the run
  instead of after (#13).
- Typed text echoed in error messages is escaped, so control codes cannot reach the terminal (#15).
- The header no longer promises 95% intervals when too few seeds were run to show any (#15).
- "1 seed" instead of "1 seeds" (#13).

## [0.1.0] - 2026-12-05
### Added
- Project set-up, continuous integration on Linux and Windows, and the `rlaudit --version` command.
- Three tiny environments: corridor, cliff walk and slippery grid.
- Random, Q-learning and SARSA agents with fixed settings.
- Statistics: interquartile mean, seeded bootstrap intervals, probability of improvement and a
  cautiously worded verdict.
- `rlaudit run` and `rlaudit list`, with Markdown, JSON and CSV output.
