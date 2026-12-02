import pytest

from rlaudit import __version__
from rlaudit.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.strip() == "rlaudit " + __version__ == "rlaudit 0.1.0"
