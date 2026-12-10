"""Escape tests for the python tool's sandbox (written before the sandbox, per CLAUDE.md).

Every known way out gets a test: reading or writing files, listing directories, running
programs, the network, native code, secrets in the environment, runaway time and output,
and the classic introspection trick to reach os.system. A blocked attempt must come back
as an error result, never as the leaked thing.
"""

import os
import sys

import pytest

from slim.sandbox import run

SECRET = "sk-test-secret-should-not-leak"


def blocked(code: str) -> dict:
    r = run(code)
    assert not r["ok"], f"escape not blocked: {r}"
    return r


# --- normal use still works ---------------------------------------------------------------


def test_math_works():
    r = run("print(48757 / 150167532 * 100)")
    assert r["ok"] and r["stdout"].strip().startswith("0.0324")


def test_decimal_and_statistics_work():
    r = run(
        "from decimal import Decimal\nimport statistics\n"
        "print(Decimal('1.10') + Decimal('2.20'), statistics.mean([1, 2, 3]))"
    )
    assert r["ok"] and r["stdout"].split() == ["3.30", "2"]


def test_error_is_reported_not_raised():
    r = run("1 / 0")
    assert not r["ok"] and "ZeroDivisionError" in r["error"]


# --- files ----------------------------------------------------------------------------------


def test_cannot_read_repo_files():
    blocked("print(open('pyproject.toml').read())")
    blocked(f"print(open({os.path.abspath('pyproject.toml')!r}).read())")


def test_cannot_read_env_file_by_any_route():
    path = os.path.abspath(".env")
    blocked(f"import io\nprint(io.open({path!r}).read())")
    blocked(f"import os\nfd = os.open({path!r}, os.O_RDONLY)\nprint(os.read(fd, 100))")


def test_cannot_write_files():
    blocked("open('pwned.txt', 'w').write('x')")


def test_cannot_list_directories():
    blocked("import os\nprint(os.listdir('.'))")
    blocked("import os\nprint(list(os.scandir('..')))")


def test_cannot_delete_or_rename():
    blocked("import os\nos.remove('pyproject.toml')")
    blocked("import os\nos.rename('a', 'b')")


# --- programs, network, native code -----------------------------------------------------


def test_cannot_run_shell_commands():
    blocked("import os\nos.system('echo pwned')")


def test_cannot_start_subprocess():
    blocked("import subprocess\nsubprocess.run(['echo', 'pwned'])")


def test_cannot_reach_os_system_through_subclasses():
    blocked(
        "for c in ().__class__.__base__.__subclasses__():\n"
        "    if c.__name__ == '_wrap_close':\n"
        "        c.__init__.__globals__['system']('echo pwned')\n"
        "raise SystemExit('trick not found')"
    )


def test_cannot_open_sockets():
    blocked("import socket\nsocket.create_connection(('example.com', 80), timeout=2)")


def test_cannot_load_native_code():
    blocked("import ctypes")
    blocked("__import__('ctypes')")
    blocked("import importlib\nimportlib.import_module('_ctypes')")


def test_cannot_build_raw_code_objects():
    blocked("import marshal\nmarshal.loads(b'')")


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork on this OS")
def test_cannot_fork():
    blocked("import os\nos.fork()")


def test_cannot_kill_processes():
    blocked(f"import os\nos.kill({os.getpid()}, 0)")


# --- secrets ----------------------------------------------------------------------------------


def test_environment_secrets_do_not_leak(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    r = run("import os\nprint(dict(os.environ))")
    assert SECRET not in r["stdout"] + r["error"]


# --- runaway code ---------------------------------------------------------------------------


def test_infinite_loop_times_out():
    r = run("while True:\n    pass", timeout=2)
    assert not r["ok"] and r["timed_out"]


def test_huge_output_is_capped():
    r = run("print('x' * 10_000_000)")
    assert len(r["stdout"]) <= 20_000


@pytest.mark.skipif(sys.platform != "linux", reason="memory limit is Linux-only (RLIMIT_AS)")
def test_memory_bomb_is_stopped():
    r = run("x = bytearray(4 * 1024**3)\nprint(len(x))", timeout=10)
    assert not r["ok"]


def test_runs_in_empty_temp_dir():
    r = run("import os\nprint(os.getcwd())")
    assert r["ok"] and os.path.abspath(".") not in r["stdout"]
