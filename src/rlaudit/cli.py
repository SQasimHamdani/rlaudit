"""Command-line entry point."""
import argparse
import math
import os
import sys
from pathlib import Path

from . import __version__
from .agents import AGENTS, AgentError, load_agent_file
from .budget import render_budget, run_budget
from .compare import render_compare, run_compare
from .envs import ENVIRONMENTS
from .protocol import run_audit
from .report import render_markdown, to_csv, to_json
from .stats import MIN_SEEDS

USAGE_ERROR = 64


class _UsageError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise _UsageError(message)


def _names(known=None):
    """Comma-separated names. With ``known`` they are checked now; otherwise after agent files load."""
    def parse(text):
        names = [name.strip() for name in text.split(",") if name.strip()]
        if not names and known is None:
            raise argparse.ArgumentTypeError("give at least one agent name, separated by commas")
        unknown = [name for name in names if known is not None and name not in known]
        if unknown or not names:
            raise argparse.ArgumentTypeError(
                f"unknown name {', '.join(unknown) or repr(text)}; choose from {', '.join(known or [])}"
            )
        return names

    return parse


def _seed_count(text):
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError("must be a whole number, 1 or more")
    return int(text)


def _difference(text):
    try:
        value = float(text)
    except ValueError:
        value = 0.0
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError("must be a number greater than 0")
    return value


def _pilot(text):
    if not text.isdigit() or int(text) < MIN_SEEDS:
        raise argparse.ArgumentTypeError(f"must be a whole number, {MIN_SEEDS} or more")
    return int(text)


def _parser():
    parser = _Parser(
        prog="rlaudit",
        description="Statistical verdicts for reinforcement-learning agents: "
        "did it learn, or get lucky? Runs on a CPU.",
    )
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("list", help="show the environments and agents")
    run = commands.add_parser("run", help="train, evaluate and report")
    run.add_argument("--seeds", type=_seed_count, default=30, help="number of seeds (default 30)")
    run.add_argument("--envs", type=_names(list(ENVIRONMENTS)), default=list(ENVIRONMENTS),
                     help="comma-separated environments (default: all)")
    run.add_argument("--agents", type=_names(), default=None,
                     help="comma-separated agents (default: all; random is always included)")
    run.add_argument("--agent-file", type=Path, action="append", default=[], metavar="FILE",
                     help="add the agents a Python file defines in AGENTS (the file is run: trust it)")
    run.add_argument("--json", type=Path, metavar="FILE", help="also write the full result as JSON")
    run.add_argument("--csv", type=Path, metavar="FILE", help="also write per-seed scores as CSV")
    compare = commands.add_parser("compare", help="compare two agents with each other on the same seeds")
    compare.add_argument("--agents", type=_names(), required=True, help="two agents to compare, as A,B")
    compare.add_argument("--seeds", type=_seed_count, default=30, help="number of seeds (default 30)")
    compare.add_argument("--envs", type=_names(list(ENVIRONMENTS)), default=list(ENVIRONMENTS),
                         help="comma-separated environments (default: all)")
    compare.add_argument("--agent-file", type=Path, action="append", default=[], metavar="FILE",
                         help="add the agents a Python file defines in AGENTS (the file is run: trust it)")
    compare.add_argument("--json", type=Path, metavar="FILE", help="also write the full result as JSON")
    budget = commands.add_parser("budget", help="estimate the seeds needed to show a difference")
    budget.add_argument("--agents", type=_names(), required=True, help="two agents to compare, as A,B")
    budget.add_argument("--difference", type=_difference, required=True,
                        help="claimed gap in mean return, in the environment's units")
    budget.add_argument("--envs", type=_names(list(ENVIRONMENTS)), default=list(ENVIRONMENTS),
                        help="comma-separated environments (default: all)")
    budget.add_argument("--pilot", type=_pilot, default=MIN_SEEDS,
                        help=f"pilot seeds (default {MIN_SEEDS})")
    budget.add_argument("--agent-file", type=Path, action="append", default=[], metavar="FILE",
                        help="add the agents a Python file defines in AGENTS (the file is run: trust it)")
    return parser


def _plain(text):
    """Printable ASCII only: control codes and look-alike letters typed by the user are shown escaped."""
    return "".join(ch if " " <= ch <= "~" else ascii(ch)[1:-1] for ch in str(text))


def _fail(message):
    print(f"error: {_plain(message)}", file=sys.stderr)
    return USAGE_ERROR


def main(argv=None):
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except _UsageError as problem:
        return _fail(problem)
    if args.command == "list":
        print("environments: " + ", ".join(ENVIRONMENTS))
        print("agents: " + ", ".join(AGENTS))
    elif args.command == "run":
        return _run(args)
    elif args.command == "compare":
        return _compare(args)
    elif args.command == "budget":
        return _budget(args)
    else:
        parser.print_help()
    return 0


def _check_writable(path):
    """Return a problem description, or None if the file can be written."""
    if path.is_dir() or not path.parent.is_dir():
        return f"cannot write {path}"
    existed = path.exists()
    try:
        with open(path, "ab"):
            pass
    except OSError as problem:
        return f"cannot write {path}: {problem.strerror}"
    if not existed:
        path.unlink()
    return None


def _same_file(first, second):
    try:
        return os.path.samefile(first, second)
    except OSError:  # one of them does not exist (yet), so it cannot be the same file
        return False


def _refuse_agent_files(outputs, agent_files):
    """Return a problem description if an output file is one of the agent files, which would erase it."""
    for path in outputs:
        for agent_file in agent_files:
            if _same_file(path, agent_file):
                return f"cannot write {path}: it is one of the agent files you are running, and the results would erase it"
    return None


def _registry(agent_files):
    registry = dict(AGENTS)
    for path in agent_files:
        registry.update(load_agent_file(path, taken=set(registry)))
    return registry


def _two_agents(args):
    """Return (registry, first, second), or an exit code when the two agents are not usable."""
    try:
        registry = _registry(args.agent_file)
    except AgentError as problem:
        return _fail(problem)
    if len(args.agents) != 2 or args.agents[0] == args.agents[1]:
        return _fail("--agents needs two different agents, as A,B")
    unknown = [name for name in args.agents if name not in registry]
    if unknown:
        return _fail(f"unknown agent {', '.join(unknown)}; choose from {', '.join(registry)}")
    return registry, args.agents[0], args.agents[1]


def _compare(args):
    if args.json:
        problem = _refuse_agent_files([args.json], args.agent_file) or _check_writable(args.json)
        if problem:
            return _fail(problem)
    chosen = _two_agents(args)
    if isinstance(chosen, int):
        return chosen
    registry, first, second = chosen
    try:
        result = run_compare(args.envs, first, second, args.seeds, registry=registry,
                             progress=lambda message: print(message, file=sys.stderr))
    except AgentError as problem:
        _fail(problem)
        return 1
    print(render_compare(result), end="")
    if args.json:
        try:
            args.json.write_text(to_json(result), encoding="ascii", newline="\n")
        except OSError as problem:
            return _fail(f"cannot write {args.json}: {problem.strerror}")
    return 0


def _budget(args):
    chosen = _two_agents(args)
    if isinstance(chosen, int):
        return chosen
    registry, first, second = chosen
    try:
        rows = run_budget(args.envs, first, second, args.difference, args.pilot, registry,
                          progress=lambda message: print(message, file=sys.stderr))
    except AgentError as problem:
        _fail(problem)
        return 1
    print(render_budget(rows, first, second, args.difference, args.pilot), end="")
    return 0


def _run(args):
    outputs = [(path, render) for path, render in ((args.json, to_json), (args.csv, to_csv)) if path]
    # Fail before minutes of training, not after.
    if args.json and args.csv and args.json.resolve() == args.csv.resolve():
        return _fail("--json and --csv name the same file; use two files")
    problem = _refuse_agent_files([path for path, _ in outputs], args.agent_file)
    if problem:
        return _fail(problem)
    for path, _ in outputs:
        problem = _check_writable(path)
        if problem:
            return _fail(problem)
    try:
        registry = _registry(args.agent_file)
    except AgentError as problem:
        return _fail(problem)
    chosen = args.agents or list(registry)
    unknown = [name for name in chosen if name not in registry]
    if unknown:
        return _fail(f"unknown agent {', '.join(unknown)}; choose from {', '.join(registry)}")
    try:
        result = run_audit(args.envs, chosen, args.seeds, registry=registry,
                           progress=lambda message: print(message, file=sys.stderr))
    except AgentError as problem:
        _fail(problem)
        return 1
    print(render_markdown(result), end="")
    for path, render in outputs:
        try:
            path.write_text(render(result), encoding="ascii", newline="\n")
        except OSError as problem:
            return _fail(f"cannot write {path}: {problem.strerror}")
    return 0
