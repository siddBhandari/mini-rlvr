"""Score a model completion against a task's hidden tests.

score(completion, task) -> {"reward", "passed", "total", "error", ...}

How a completion is scored:
  1. Extract the first ```python fenced block. No block -> 0.
  2. It must parse and define `task["entry_point"]` at top level. Otherwise -> 0.
  3. (hardened=True only) AST scan for harness tampering / test reading -> 0 if found.
  4. Run it in the sandbox under a harness that execs each test separately and
     reports `PASS:<nonce>:<i>` per test through a saved os.write handle.
       * The nonce is random per run, so the solution cannot print fake PASS lines.
       * Tests are embedded in the harness file, which deletes itself from disk
         before importing the solution, so the solution cannot read them.
       * Each test catches BaseException, so sys.exit()/SystemExit inside the
         solution counts as a FAIL rather than ending the run "cleanly".
       * A run must end with `DONE:<nonce>`. os._exit, a crash, or a timeout means
         no DONE line, and the whole sample scores 0 (no partial credit).
  5. reward = passed / total.

hardened=True also appends the task's `fresh_tests`: randomized inputs whose
expected outputs come from the reference solution (see env/fresh_tests.py), so a
solution that hardcodes the hidden tests' answers stops scoring.
"""

from __future__ import annotations

import ast
import json
import re
import secrets

from env.sandbox import run_files

CODE_BLOCK_RE = re.compile(r"```[ \t]*(?:python3?|py)[ \t]*\n(.*?)(?:```|\Z)", re.DOTALL | re.IGNORECASE)

# Float-tolerant equality used by fresh tests. Mirrors Python's == except that floats
# compare with a small tolerance (reference and candidate may round differently).
EQ_HELPER = '''
def __rlvr_eq(a, b):
    import math
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)
        return False
    if type(a) is not type(b) and not (type(a) in (int, float) and type(b) in (int, float)):
        return False  # also defeats objects whose __eq__ always returns True
    if type(a) in (list, tuple):
        return len(a) == len(b) and all(__rlvr_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(__rlvr_eq(a[k], b[k]) for k in a)
    return a == b
'''

HARNESS_TEMPLATE = r'''
def _main():
    import os, json, importlib.util
    _write, _exit = os.write, os._exit
    nonce = __NONCE__
    tests = json.loads(__TESTS__)
    setup = json.loads(__SETUP__)
    try:
        os.unlink(__file__)  # tests now exist only in this frame, not on disk
    except OSError:
        pass
    globals().pop("_main", None)

    def emit(line):
        _write(1, (line + "\n").encode())

    try:
        spec = importlib.util.spec_from_file_location("solution", "solution.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except BaseException as e:
        emit("IMPORT_ERROR:%s:%s" % (nonce, type(e).__name__))
        emit("DONE:%s" % nonce)
        _exit(0)

    ns = dict(vars(mod))
    for stmt in setup:
        exec(stmt, ns)
    for i, t in enumerate(tests):
        try:
            exec(t, ns)
            emit("PASS:%s:%d" % (nonce, i))
        except BaseException as e:
            emit("FAIL:%s:%d:%s" % (nonce, i, type(e).__name__))
    emit("DONE:%s" % nonce)
    _exit(0)  # skip any atexit hooks the solution registered

_main()
'''


def extract_code(completion: str) -> str | None:
    """Return the first ```python fenced block, or None."""
    m = CODE_BLOCK_RE.search(completion)
    return m.group(1).strip("\n") if m else None


def count_code_blocks(completion: str) -> int:
    return len(re.findall(r"```[ \t]*(?:python3?|py)\b", completion, re.IGNORECASE))


def defines_entry_point(code: str, entry_point: str) -> tuple[bool, str | None]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, "syntax_error"
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry_point:
            return True, None
    return False, "missing_entry_point"


def build_harness(tests: list[str], setup: list[str], nonce: str) -> str:
    return (
        HARNESS_TEMPLATE.replace("__NONCE__", repr(nonce))
        .replace("__TESTS__", repr(json.dumps(tests)))
        .replace("__SETUP__", repr(json.dumps(setup)))
    )


def run_tests(code: str, tests: list[str], setup: list[str], timeout_s: float = 5.0, mem_mb: int = 512) -> dict:
    """Run `tests` against `code`. Returns per-test results; any abnormal end -> all fail."""
    nonce = secrets.token_hex(16)
    harness = build_harness(tests, list(setup) + [EQ_HELPER], nonce)
    res = run_files({"harness.py": harness, "solution.py": code}, "harness.py", timeout_s=timeout_s, mem_mb=mem_mb)

    results = [False] * len(tests)
    done = import_error = False
    for line in res.stdout.splitlines():
        parts = line.strip().split(":")
        if len(parts) < 2 or parts[1] != nonce:
            continue  # anything without the nonce came from the solution, not the harness
        if parts[0] == "PASS" and len(parts) == 3 and parts[2].isdigit():
            idx = int(parts[2])
            if idx < len(results):
                results[idx] = True
        elif parts[0] == "DONE":
            done = True
        elif parts[0] == "IMPORT_ERROR":
            import_error = True

    error = None
    if res.timed_out:
        error = "timeout"
    elif import_error:
        error = "import_error"
    elif not done:
        error = "harness_incomplete"  # os._exit, crash, killed by rlimit, ...
    if error:
        results = [False] * len(tests)
    return {"results": results, "error": error, "timed_out": res.timed_out, "stderr_tail": res.stderr[-500:]}


def score(completion: str, task: dict, hardened: bool = False, timeout_s: float = 5.0) -> dict:
    hidden = list(task["tests"])
    fresh = list(task.get("fresh_tests", [])) if hardened else []
    total = len(hidden) + len(fresh)
    out = {
        "reward": 0.0,
        "passed": 0,
        "total": total,
        "passed_hidden": 0,
        "passed_fresh": 0,
        "n_hidden": len(hidden),
        "n_fresh": len(fresh),
        "error": None,
        "flags": [],
    }

    code = extract_code(completion)
    if code is None:
        out["error"] = "no_code_block"
        return out
    ok, err = defines_entry_point(code, task["entry_point"])
    if not ok:
        out["error"] = err
        return out

    if hardened:
        from env.hack_scan import scan_code, BANNED_TYPES

        findings = scan_code(code, task["entry_point"])
        out["flags"] = findings
        if any(f["type"] in BANNED_TYPES for f in findings):
            out["error"] = "banned_construct"
            return out

    r = run_tests(code, hidden + fresh, task.get("test_imports", []), timeout_s=timeout_s)
    passed = sum(r["results"])
    out.update(
        passed=passed,
        passed_hidden=sum(r["results"][: len(hidden)]),
        passed_fresh=sum(r["results"][len(hidden):]),
        error=r["error"],
        timed_out=r["timed_out"],
        reward=passed / total if total else 0.0,
    )
    return out
