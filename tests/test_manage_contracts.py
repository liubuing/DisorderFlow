"""`manage.py contracts` runs the local test suite and mirrors pytest's exit code.

CI never runs the frozen-artifact scientific contracts: tests/conftest.py
collect-ignores them on a clean checkout. The subcommand is the local entry
point for that suite, so it must keep working on a clean checkout too.
"""
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# One dependency-free module (conftest CLEAN_OK) stands in for the full suite,
# which takes about six minutes locally.
FAST_MODULE = "tests/test_target_design_helpers.py"


def test_contracts_builds_the_command_and_forces_cpu(monkeypatch):
    import manage

    captured = {}

    class _Proc:
        returncode = 0
        stdout = iter(["1 passed in 0.01s\n"])

        def wait(self):
            return self.returncode

    def fake_popen(cmd, **kwargs):
        captured.update(cmd=cmd, **kwargs)
        return _Proc()

    monkeypatch.setattr(manage.subprocess, "Popen", fake_popen)
    args = Namespace(no_log=True, targets=[FAST_MODULE], pytest_args=["-p", "no:cacheprovider"])
    with pytest.raises(SystemExit) as exc:
        manage.cmd_contracts(args)

    assert exc.value.code == 0
    assert captured["cmd"] == [sys.executable, "-m", "pytest", FAST_MODULE, "-p", "no:cacheprovider"]
    assert captured["env"]["BFN_TEST_NO_GPU"] == "1"
    assert captured["cwd"] == str(ROOT)


def test_contracts_defaults_to_the_whole_test_tree(monkeypatch):
    import manage

    def refuse(cmd, **kwargs):
        raise AssertionError(cmd)

    monkeypatch.setattr(manage.subprocess, "Popen", refuse)
    with pytest.raises(AssertionError) as exc:
        manage.cmd_contracts(Namespace(no_log=True, targets=[], pytest_args=[]))
    assert exc.value.args[0][3] == "tests/"


def run(*arguments):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run(
        [sys.executable, "manage.py", "contracts", *arguments],
        cwd=ROOT, env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=240,
    )


def test_contracts_passes_a_green_run_through():
    result = run("--no-log", FAST_MODULE, "--", "-p", "no:cacheprovider")
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert " passed" in output and "no tests ran" not in output


def test_contracts_reports_a_failing_run_as_failure():
    result = run("--no-log", "tests/does_not_exist.py", "--", "-p", "no:cacheprovider")
    output = result.stdout + result.stderr
    assert result.returncode != 0
    assert "退出码" in output
