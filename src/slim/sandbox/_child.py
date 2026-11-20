"""Sandbox child: runs one snippet of model-written code, locked down. Not imported by the parent.

Started as `python -I -S _child.py` in an empty temp dir with an almost empty environment.
It preloads the allowed modules, then installs an audit hook (which cannot be removed) that
blocks every new import and every file, process, network, native-code and introspection
event, then runs the code from stdin. Output is capped here and again in the parent.
"""

import sys

ALLOWED = (
    "math", "cmath", "decimal", "fractions", "statistics", "datetime", "re", "json",
    "itertools", "functools", "collections", "operator", "numbers", "string",
)  # fmt: skip
for _m in ALLOWED:
    __import__(_m)

MAX_OUT = 20_000
BLOCKED_PREFIXES = (
    "os.", "subprocess.", "socket.", "ctypes.", "_winapi.", "shutil.", "urllib.", "http.",
    "winreg.", "msvcrt.", "mmap.", "glob.", "tempfile.", "marshal.", "pickle.", "gc.",
    "code.__new__", "function.__new__", "sys.addaudithook", "sys.settrace", "sys.setprofile",
    "sys._current_frames", "webbrowser.", "ftplib.", "smtplib.", "_posixsubprocess.",
    "builtins.input", "cpython.",
)  # fmt: skip
BLOCKED_ATTRS = {"__globals__", "__code__", "__builtins__", "__closure__", "f_globals", "f_locals"}


def _hook(event: str, args: tuple) -> None:
    if event == "import":
        if args[0] not in sys.modules:
            raise PermissionError(f"sandbox: import of {args[0]} is not allowed")
    elif event == "open" or event.startswith(BLOCKED_PREFIXES):
        raise PermissionError(f"sandbox: {event} is not allowed")
    elif event == "object.__getattr__" and args[1] in BLOCKED_ATTRS:
        raise PermissionError(f"sandbox: access to {args[1]} is not allowed")


class _Capped:
    def __init__(self, stream):
        self.stream, self.left = stream, MAX_OUT

    def write(self, s: str) -> int:
        if self.left > 0:
            self.stream.write(s[: self.left])
            self.left -= len(s)
        return len(s)

    def flush(self) -> None:
        self.stream.flush()


def main() -> None:
    code = sys.stdin.read()
    sys.stdout, sys.stderr = _Capped(sys.stdout), _Capped(sys.stderr)
    sys.addaudithook(_hook)
    try:
        exec(compile(code, "<sandbox>", "exec"), {"__name__": "__sandbox__"})
    except BaseException as e:  # report every failure, including SystemExit
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        sys.stdout.flush()
        raise SystemExit(1) from None


main()
