"""Run untrusted Python in a fresh, resource-limited subprocess.

Threat model: a small policy model that may stumble into harness-breaking code
(sys.exit, infinite loops, huge allocations, file access). This is process-level
isolation, not a security boundary against a determined human attacker. For that,
run the same call inside a Docker container with --network=none and a read-only
filesystem (see README, "What I'd do next").

What the sandbox does:
  * fresh temp directory as cwd, deleted afterwards
  * `python -I` (isolated mode: ignores PYTHON* env vars, user site-packages, cwd on sys.path)
  * minimal environment: no proxies, no HOME, no credentials
  * RLIMIT_CPU, RLIMIT_AS (enforced on Linux, best effort on macOS), RLIMIT_FSIZE,
    RLIMIT_NOFILE, RLIMIT_CORE
  * wall-clock timeout; the whole process group is killed on timeout
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass, asdict

try:
    import resource  # POSIX only
except ImportError:  # pragma: no cover - Windows
    resource = None


@dataclass
class SandboxResult:
    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool

    def to_dict(self) -> dict:
        return asdict(self)


MAX_OUTPUT_BYTES = 64_000


def _limits(timeout_s: float, mem_mb: int):
    """Return a preexec_fn that applies rlimits in the child before exec."""

    def apply():
        os.setsid()  # own process group, so a timeout can kill any children too
        if resource is None:
            return
        cpu = max(1, int(timeout_s) + 1)
        for lim, val in (
            (resource.RLIMIT_CPU, (cpu, cpu + 1)),
            (resource.RLIMIT_AS, (mem_mb * 1024 * 1024,) * 2),  # ignored by macOS
            (resource.RLIMIT_FSIZE, (1024 * 1024,) * 2),  # max 1 MB per written file
            (resource.RLIMIT_NOFILE, (64, 64)),
            (resource.RLIMIT_CORE, (0, 0)),
        ):
            try:
                resource.setrlimit(lim, val)
            except (ValueError, OSError):
                pass

    return apply


def _clean_env() -> dict:
    # Deliberately tiny: no proxies (so no easy network route), no tokens, no HOME.
    return {
        "PATH": os.path.dirname(sys.executable) + ":/usr/bin:/bin",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": "C.UTF-8",
    }


def run_files(
    files: dict[str, str],
    entry: str,
    timeout_s: float = 5.0,
    mem_mb: int = 512,
) -> SandboxResult:
    """Write `files` into a fresh temp dir and run `python -I <entry>` there."""
    with tempfile.TemporaryDirectory(prefix="rlvr_") as tmp:
        for name, content in files.items():
            with open(os.path.join(tmp, name), "w") as f:
                f.write(content)
        proc = subprocess.Popen(
            [sys.executable, "-I", entry],
            cwd=tmp,
            env=_clean_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=_limits(timeout_s, mem_mb),
        )
        timed_out = False
        try:
            out, err = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, err = proc.communicate()
        return SandboxResult(
            stdout=out[:MAX_OUTPUT_BYTES].decode("utf-8", "replace"),
            stderr=err[:MAX_OUTPUT_BYTES].decode("utf-8", "replace"),
            exit_code=proc.returncode,
            timed_out=timed_out,
        )


def run_code(code: str, timeout_s: float = 5.0, mem_mb: int = 512) -> SandboxResult:
    """Run a single standalone script in the sandbox."""
    return run_files({"main.py": code}, "main.py", timeout_s=timeout_s, mem_mb=mem_mb)
