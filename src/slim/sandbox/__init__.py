"""Isolated Python tool execution. A security boundary.

`run(code)` executes model-written code in a fresh `python -I -S` process: empty temp dir as
cwd, no inherited environment (no API keys), a wall-clock timeout, capped output, a memory
limit on Linux, and an audit hook in the child (`_child.py`) that blocks new imports, files,
processes, network, native code and frame/globals introspection. Only a few math modules
are preloaded. Every escape path has a test in `tests/test_sandbox.py`.

This is the dev and slice sandbox (D13). Before RL rollouts it runs inside an OS-level
jail as well (container or nsjail with no network), since an audit hook is one layer.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

CHILD = Path(__file__).with_name("_child.py")
MAX_OUT = 20_000
MEM_BYTES = 1024**3


def _limits() -> None:  # Linux only, runs in the child before exec
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (MEM_BYTES, MEM_BYTES))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run(code: str, timeout: float = 10) -> dict:
    """-> {ok, stdout, error, timed_out}. Never raises on bad code."""
    env = {"PYTHONIOENCODING": "utf-8"}
    if sys.platform == "win32":
        env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", r"C:\Windows")
    with tempfile.TemporaryDirectory(prefix="slim-sbx-") as cwd:
        try:
            p = subprocess.run(
                [sys.executable, "-I", "-S", str(CHILD)],
                input=code,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=cwd,
                env=env,
                timeout=timeout,
                preexec_fn=None if sys.platform == "win32" else _limits,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "stdout": "",
                "error": f"timed out after {timeout}s",
                "timed_out": True,
            }
    return {
        "ok": p.returncode == 0,
        "stdout": p.stdout[:MAX_OUT],
        "error": p.stderr[-MAX_OUT:].strip(),
        "timed_out": False,
    }
