from pathlib import Path

import pytest

from rlaudit.agents import AGENTS, AgentError, load_agent_file
from rlaudit.cli import main
from rlaudit.protocol import run_audit

GOOD = '''
class Stay:
    def __init__(self, n_states, n_actions, rng):
        pass
    def act(self, state, greedy=False):
        return 0
    def update(self, *args):
        pass

AGENTS = {"stay": Stay}
'''


def write(tmp_path, text, name="mine.py"):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_a_valid_file_adds_its_agents(tmp_path):
    loaded = load_agent_file(write(tmp_path, GOOD), taken=set(AGENTS))
    assert list(loaded) == ["stay"]


@pytest.mark.parametrize(
    "text",
    [
        "x = 1",                                  # no AGENTS
        "AGENTS = []",                            # not a dict
        "AGENTS = {'random': object}",            # reuses a built-in name
        "AGENTS = {'Bad Name': object}",          # unusable name
        "AGENTS = {'ok': 3}",                     # not callable
        "AGENTS = {",                             # syntax error
        "raise RuntimeError('boom')",             # fails on import
    ],
)
def test_a_bad_file_is_refused_with_one_clear_message(tmp_path, text):
    with pytest.raises(AgentError) as problem:
        load_agent_file(write(tmp_path, text), taken=set(AGENTS))
    assert "\n" not in str(problem.value)


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(AgentError):
        load_agent_file(tmp_path / "nope.py", taken=set())


def test_an_out_of_range_action_is_an_error_not_a_silent_move(tmp_path):
    bad = GOOD.replace("return 0", "return 7").replace('"stay"', '"wild"')
    registry = load_agent_file(write(tmp_path, bad), taken=set(AGENTS))
    with pytest.raises(AgentError) as problem:
        run_audit(["corridor"], ["wild"], 1, registry={**AGENTS, **registry})
    assert "wild" in str(problem.value) and "7" in str(problem.value)


def test_a_float_action_is_refused(tmp_path):
    bad = GOOD.replace("return 0", "return 1.5").replace('"stay"', '"half"')
    registry = load_agent_file(write(tmp_path, bad), taken=set(AGENTS))
    with pytest.raises(AgentError):
        run_audit(["corridor"], ["half"], 1, registry={**AGENTS, **registry})


def test_a_crash_in_user_code_names_the_agent(tmp_path):
    bad = GOOD.replace("return 0", "raise KeyError('oops')").replace('"stay"', '"crashy"')
    registry = load_agent_file(write(tmp_path, bad), taken=set(AGENTS))
    with pytest.raises(AgentError) as problem:
        run_audit(["corridor"], ["crashy"], 1, registry={**AGENTS, **registry})
    assert "crashy" in str(problem.value) and "KeyError" in str(problem.value)


def test_custom_agents_are_run_listed_and_flagged(tmp_path, capsys):
    path = write(tmp_path, GOOD)
    assert main(["run", "--seeds", "2", "--envs", "corridor", "--agent-file", str(path),
                 "--agents", "stay"]) == 0
    out = capsys.readouterr().out
    assert "| corridor | stay |" in out and "loaded from a file" in out


def test_without_a_file_the_report_has_no_custom_note(capsys):
    assert main(["run", "--seeds", "2", "--envs", "corridor", "--agents", "sarsa"]) == 0
    assert "loaded from a file" not in capsys.readouterr().out


def test_cli_reports_a_bad_file_and_a_crash(tmp_path, capsys):
    assert main(["run", "--agent-file", str(tmp_path / "missing.py")]) == 64
    assert capsys.readouterr().err.startswith("error:")
    bad = write(tmp_path, GOOD.replace("return 0", "raise KeyError('oops')"), "bad.py")
    assert main(["run", "--seeds", "2", "--envs", "corridor", "--agent-file", str(bad),
                 "--agents", "stay"]) == 1
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) >= 1 and err[-1].startswith("error:") and "stay" in err[-1]


def test_an_unknown_agent_name_still_exits_64(capsys):
    assert main(["run", "--agents", "nope"]) == 64
    assert capsys.readouterr().err.startswith("error:")


def test_the_shipped_example_runs(capsys):
    example = Path(__file__).resolve().parent.parent / "examples" / "optimistic_q.py"
    assert main(["run", "--seeds", "2", "--envs", "corridor", "--agent-file", str(example),
                 "--agents", "optimisticq"]) == 0
    assert "| corridor | optimisticq |" in capsys.readouterr().out


def test_an_agent_file_can_import_a_helper_next_to_it_and_use_a_dataclass(tmp_path, capsys):
    (tmp_path / "agent_helper.py").write_text("ACTION = 1\n")
    path = write(tmp_path, '''
from dataclasses import dataclass
import agent_helper

@dataclass
class Fixed:
    n_states: int
    n_actions: int
    rng: object
    def act(self, state, greedy=False):
        return agent_helper.ACTION
    def update(self, *args):
        pass

AGENTS = {"fixed": Fixed}
''')
    assert main(["run", "--seeds", "2", "--envs", "corridor", "--agent-file", str(path),
                 "--agents", "fixed"]) == 0
    assert "| corridor | fixed |" in capsys.readouterr().out


def test_loading_a_file_leaves_the_import_path_alone(tmp_path):
    import sys

    before = list(sys.path)
    load_agent_file(write(tmp_path, GOOD), taken=set(AGENTS))
    assert sys.path == before


def test_an_agent_that_does_not_allow_setting_rng_still_runs(tmp_path, capsys):
    path = write(tmp_path, '''
class Slotted:
    __slots__ = ("n",)
    def __init__(self, n_states, n_actions, rng):
        self.n = n_actions
    def act(self, state, greedy=False):
        return 0
    def update(self, *args):
        pass

AGENTS = {"slotted": Slotted}
''')
    assert main(["run", "--seeds", "2", "--envs", "corridor", "--agent-file", str(path),
                 "--agents", "slotted"]) == 0


@pytest.mark.parametrize("command, flag", [("run", "--json"), ("run", "--csv"), ("compare", "--json")])
def test_an_output_file_that_is_the_agent_file_is_refused_before_the_run(tmp_path, capsys, command, flag):
    mine = write(tmp_path, GOOD)
    # spelled differently on purpose: the check has to compare files, not text
    same = tmp_path / "." / "mine.py"
    arguments = [command, "--agent-file", str(mine), flag, str(same), "--envs", "corridor", "--seeds", "5"]
    arguments += ["--agents", "stay,random" if command == "compare" else "stay"]
    assert main(arguments) == 64
    captured = capsys.readouterr()
    assert captured.err.startswith("error:") and "agent file" in captured.err
    assert captured.out == "" and "running stay on" not in captured.err and "running random on" not in captured.err
    assert mine.read_text() == GOOD


def test_other_output_files_next_to_an_agent_file_still_work(tmp_path, capsys):
    mine = write(tmp_path, GOOD)
    result = tmp_path / "result.json"
    assert main(["run", "--agent-file", str(mine), "--agents", "stay", "--envs", "corridor",
                 "--seeds", "5", "--json", str(result)]) == 0
    assert '"stay"' in result.read_text() and mine.read_text() == GOOD
