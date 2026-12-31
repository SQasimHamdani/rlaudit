import time

import pytest

from rlaudit import __version__
from rlaudit.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.strip() == "rlaudit " + __version__ == "rlaudit 0.4.1"


def test_list_names_environments_and_agents(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    for name in ("corridor", "cliffwalk", "slipperygrid", "random", "qlearning", "sarsa"):
        assert name in out


def test_one_seed_runs_but_gives_no_verdict(capsys):
    assert main(["run", "--seeds", "1", "--envs", "corridor"]) == 0
    assert "not shown (too few seeds)" in capsys.readouterr().out


@pytest.mark.parametrize(
    "arguments",
    [
        ["run", "--seeds", "0"],
        ["run", "--seeds", "-3"],
        ["run", "--seeds", "many"],
        ["run", "--envs", "nope"],
        ["run", "--agents", "nope"],
        ["run", "--envs", ""],
        ["nope"],
    ],
)
def test_invalid_input_is_one_error_line_and_exit_64(arguments, capsys):
    assert main(arguments) == 64
    lines = capsys.readouterr().err.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("error:")


def test_run_writes_json_and_csv_and_ignores_repeats(tmp_path, capsys):
    json_file, csv_file = tmp_path / "a.json", tmp_path / "a.csv"
    code = main(["run", "--seeds", "5", "--envs", "corridor,corridor", "--agents", "sarsa",
                 "--json", str(json_file), "--csv", str(csv_file)])
    assert code == 0
    assert capsys.readouterr().out.count("| corridor | sarsa |") == 1
    assert '"sarsa"' in json_file.read_text()
    assert len(csv_file.read_text().splitlines()) == 11


def test_an_unwritable_output_file_is_reported_before_the_run(tmp_path, capsys):
    assert main(["run", "--json", str(tmp_path / "missing" / "a.json")]) == 64
    captured = capsys.readouterr()
    assert captured.err.startswith("error:") and captured.out == ""


def test_a_small_run_is_quick(capsys):
    started = time.perf_counter()
    assert main(["run", "--seeds", "5", "--envs", "corridor"]) == 0
    assert time.perf_counter() - started < 30


def test_the_same_file_for_json_and_csv_is_refused_before_the_run(tmp_path, capsys):
    target = tmp_path / "out.dat"
    assert main(["run", "--json", str(target), "--csv", str(target)]) == 64
    captured = capsys.readouterr()
    assert captured.err.startswith("error:") and "same" in captured.err and captured.out == ""
    assert not target.exists()


def test_a_read_only_output_file_is_refused_before_the_run(tmp_path, capsys):
    import os
    import stat

    target = tmp_path / "locked.json"
    target.write_text("keep me")
    os.chmod(target, stat.S_IREAD)
    try:
        assert main(["run", "--json", str(target)]) == 64
    finally:
        os.chmod(target, stat.S_IREAD | stat.S_IWRITE)
    captured = capsys.readouterr()
    assert captured.err.startswith("error:") and captured.out == ""
    assert target.read_text() == "keep me"


def test_checking_an_output_path_leaves_no_file_behind(tmp_path):
    from rlaudit.cli import _check_writable

    target = tmp_path / "new.csv"
    assert _check_writable(target) is None
    assert not target.exists()


@pytest.mark.parametrize("flag", ["--envs", "--agents", "--seeds"])
def test_text_typed_by_the_user_is_not_echoed_raw(flag, capsys):
    assert main(["run", flag, "a\x1b[2Jb\u00fc\u202e"]) == 64
    err = capsys.readouterr().err
    assert all(" " <= ch <= "~" or ch == "\n" for ch in err)
    if flag != "--seeds":  # the seed message does not repeat the input
        assert "2J" in err


@pytest.mark.parametrize("command", ["run", "compare", "budget"])
def test_a_list_of_only_commas_says_what_to_do(command, capsys):
    assert main([command, "--agents", ",,"]) == 64
    err = capsys.readouterr().err
    assert err.startswith("error:") and "at least one agent" in err and "unknown name" not in err
