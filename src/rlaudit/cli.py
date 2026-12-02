"""Command-line entry point."""
import argparse

from . import __version__


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="rlaudit",
        description="Statistical verdicts for reinforcement-learning agents: "
        "did it learn, or get lucky? Runs on a CPU.",
    )
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    parser.parse_args(argv)
    return 0
