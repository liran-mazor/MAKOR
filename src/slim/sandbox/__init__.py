"""Isolated Python tool execution. A security boundary.

`run(code)` executes model-written code in a fresh `python -I -S` process: empty temp dir as
cwd, no inherited environment (no API keys), a wall-clock timeout, capped output, a memory
limit on Linux, and an audit hook in the child (`_child.py`) that blocks new imports, files,
processes, network, native code and frame/globals introspection. Only a few math modules
are preloaded. Every escape path has a test in `tests/test_sandbox.py`.

This is the inner wall (D13, D51). On Linux with SLIM_NSJAIL set, the child also runs inside
an nsjail jail (`nsjail.cfg`, D57): no network, no host files, no /proc, empty env, seccomp
blocklist. RL rollouts require it, since an audit hook is one layer. Jail tests: test_jail.py.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

CHILD = Path(__file__).with_name("_child.py")
JAIL_CFG = Path(__file__).with_name("nsjail.cfg")
MAX_OUT = 20_000
MEM_BYTES = 1024**3


def jail_prefix() -> list[str]:
    """nsjail command prefix when SLIM_NSJAIL names the binary (the outer wall, D57), else []."""
    nsj = os.environ.get("SLIM_NSJAIL")
    if not nsj:
        return []
    if not Path(nsj).is_file():
        raise RuntimeError(f"SLIM_NSJAIL={nsj} is not a file; refusing to run without the jail")
    mounts = {sys.base_prefix, sys.prefix, str(CHILD.parent)} - {"/usr"}
    ro = [a for p in sorted(mounts) for a in ("-R", p)]
    return [nsj, "--config", str(JAIL_CFG), *ro, "--"]


def _limits() -> None:  # POSIX only, runs in the child before exec
    import resource

    if sys.platform == "linux":  # macOS refuses to lower RLIMIT_AS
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
                [*jail_prefix(), sys.executable, "-I", "-S", str(CHILD)],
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
