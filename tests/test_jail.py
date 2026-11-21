"""Escape tests for the sandbox's outer wall, the nsjail jail (D57).

Each test runs plain Python inside the jail WITHOUT the inner audit hook, as if the hook had
been broken, and checks the jail alone still holds. Runs only where SLIM_NSJAIL is set (a Linux
VM, not a gVisor container like Modal): `runs/sandbox_tests_vultr.sh`. The full sandbox (both
walls) is covered by running tests/test_sandbox.py with SLIM_NSJAIL set too.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from slim.sandbox import jail_prefix, run

pytestmark = pytest.mark.skipif(not os.environ.get("SLIM_NSJAIL"), reason="needs nsjail")
SECRET = "sk-test-secret-should-not-leak"


def bare(code: str) -> subprocess.CompletedProcess:
    """Plain python in the jail, no audit hook: only the outer wall stands."""
    p = subprocess.run(
        [*jail_prefix(), sys.executable, "-I", "-S", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
    )
    # nsjail logs fatal setup errors as "[F]"; a jail that never started proves nothing
    assert "[F]" not in p.stderr, f"jail did not start: {p.stderr[-300:]!r}"
    return p


def held(code: str) -> None:
    p = bare(code)
    assert p.returncode != 0, f"jail did not hold: {p.stdout!r} {p.stderr[-300:]!r}"


def test_jail_runs_math():
    p = bare("print(856 / 4140 * 100)")
    assert p.returncode == 0 and p.stdout.startswith("20.67"), p.stderr[-300:]


def test_full_sandbox_runs_inside_jail():
    r = run("print(sum(range(10)))")
    assert r["ok"] and r["stdout"].strip() == "45", r


# --- network ----------------------------------------------------------------------------------


def test_no_network_socket():
    held("import socket; socket.socket()")


def test_no_network_interfaces():
    held("import socket; socket.create_connection(('1.1.1.1', 53), timeout=2)")


# --- files --------------------------------------------------------------------------------------


def test_repo_and_secrets_not_visible():
    repo = Path(__file__).resolve().parents[1]
    held(f"print(open({str(repo / 'pyproject.toml')!r}).read())")
    held(f"print(open({str(repo / '.env')!r}).read())")
    held("print(open('/etc/passwd').read())")
    held("import os; print(os.listdir('/root'))")


def test_no_proc_to_probe_the_host():
    held("import os; print(os.listdir('/proc'))")


def test_system_is_read_only():
    held("open('/usr/pwned', 'w').write('x')")


def test_scratch_space_is_small():
    held("open('/tmp/big', 'wb').write(b'x' * 64 * 1024 * 1024)")


# --- processes and kernel -------------------------------------------------------------------


def test_cannot_see_host_processes():
    p = bare("import os\ntry:\n os.kill(1, 0); print('pid1')\nexcept OSError as e: print(e)")
    assert "pid1" not in p.stdout or os.getpid() != 1  # pid 1 is the jail's own process


def test_cannot_leave_the_namespaces():
    held("import os; os.unshare(os.CLONE_NEWNS)")


def test_cannot_trace_other_processes():
    held("import ctypes; assert ctypes.CDLL(None).ptrace(0, 0, 0, 0) == 0")


# --- secrets and limits -----------------------------------------------------------------------


def test_environment_is_empty(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    p = bare("import os; print(dict(os.environ))")
    assert SECRET not in p.stdout + p.stderr


def test_memory_bomb_is_stopped():
    held("x = bytearray(2 * 1024**3); print(len(x))")


def test_cpu_hog_is_stopped():
    held("while True: pass")


def test_missing_jail_binary_refuses_to_run(monkeypatch):
    monkeypatch.setenv("SLIM_NSJAIL", "/nonexistent/nsjail")
    with pytest.raises(RuntimeError):
        run("print(1)")
