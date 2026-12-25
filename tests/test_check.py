"""python -m peregrine.check, and the two promises only it tries: the same bits on
1 to 8 threads whatever the CPU count, and a forked process that answers.
"""

import os

import pytest

from peregrine import check


def test_one_to_eight_threads_give_the_same_bits(capsys):
    assert check.check_bits(), capsys.readouterr().out


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork here")
def test_a_forked_child_gives_the_parents_bits(capsys):
    # libgomp's workers do not survive fork(), and a child that waited for them
    # would never answer.
    assert check.check_fork(), capsys.readouterr().out


def test_the_exit_code_follows_the_promises(monkeypatch, capsys):
    monkeypatch.setattr(check, "check_bits", lambda: True)
    monkeypatch.setattr(check, "check_accuracy", lambda: True)
    monkeypatch.setattr(check, "check_fork", lambda: True)
    assert check.main([]) == 0
    monkeypatch.setattr(check, "check_accuracy", lambda: False)
    assert check.main([]) == 1
    assert "BROKEN" in capsys.readouterr().out
