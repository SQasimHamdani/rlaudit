"""Command-line entry point."""
import argparse
import sys
from pathlib import Path

from . import __version__
from .agents import AGENTS, AgentError, load_agent_file
from .envs import ENVIRONMENTS
from .protocol import run_audit
from .report import render_markdown, to_csv, to_json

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


def _run(args):
    outputs = [(path, render) for path, render in ((args.json, to_json), (args.csv, to_csv)) if path]
    # Fail before minutes of training, not after.
    if args.json and args.csv and args.json.resolve() == args.csv.resolve():
        return _fail("--json and --csv name the same file; use two files")
    for path, _ in outputs:
        problem = _check_writable(path)
        if problem:
            return _fail(problem)
    registry = dict(AGENTS)
    try:
        for path in args.agent_file:
            registry.update(load_agent_file(path, taken=set(registry)))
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
