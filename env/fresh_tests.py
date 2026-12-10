"""Generate fresh randomized tests for a task by differential testing.

For each hidden test like `assert f([1, 2, 3], 4) == 10`, take the expression that
contains the call (`f([1, 2, 3], 4)`), mutate its literal arguments (keeping types and
sign), and run the *reference* solution on the new inputs to get expected values.
Each fresh test becomes:

    assert __rlvr_eq(f([3, 2, 1, 1], 5), <reference output>)

A solution that hardcodes the hidden tests' answers fails these. Caveat: on inputs
the problem statement leaves ambiguous, a correct-but-different solution can also
fail them; the audit reports how often fresh tests fail a sample that passed every
hidden test, so this cost is visible rather than hidden.
"""

from __future__ import annotations

import ast
import copy
import json
import random
import string

from env.sandbox import run_code

_SKIP = object()


def _lit(node):
    try:
        return ast.literal_eval(node)
    except Exception:
        return _SKIP


def _mutate_str(s: str, rng: random.Random) -> str:
    if not s:
        return s
    chars = list(s)
    op = rng.choice(["swap", "replace", "shuffle", "drop"] if len(s) > 1 else ["replace"])
    if op == "shuffle":
        rng.shuffle(chars)
    elif op == "swap":
        i, j = rng.sample(range(len(chars)), 2)
        chars[i], chars[j] = chars[j], chars[i]
    elif op == "drop":
        del chars[rng.randrange(len(chars))]
    else:
        i = rng.randrange(len(chars))
        c = chars[i]
        pool = (string.ascii_lowercase if c.islower() else string.ascii_uppercase if c.isupper()
                else string.digits if c.isdigit() else None)
        if pool:
            chars[i] = rng.choice(pool)
    return "".join(chars)


def mutate(v, rng: random.Random, depth: int = 0):
    """Return a value of the same type and shape as `v`, nudged."""
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, int):
        if abs(v) > 1000:
            return v + rng.randint(-abs(v) // 10, abs(v) // 10)
        nv = v + rng.choice([-2, -1, 1, 2, 3])
        return max(nv, 0) if v >= 0 else nv
    if isinstance(v, float):
        return round(v * rng.uniform(0.5, 1.5), 3)
    if isinstance(v, str):
        return _mutate_str(v, rng)
    if isinstance(v, (list, tuple)):
        items = [mutate(x, rng, depth + 1) if rng.random() < 0.7 else x for x in v]
        if items and depth == 0:
            r = rng.random()
            if r < 0.25:
                items.append(mutate(rng.choice(items), rng, depth + 1))
            elif r < 0.45 and len(items) > 2:
                del items[rng.randrange(len(items))]
        return type(v)(items)
    if isinstance(v, set):
        return {mutate(x, rng, depth + 1) for x in v}
    if isinstance(v, dict):
        return {k: mutate(x, rng, depth + 1) for k, x in v.items()}
    return v


def _probe(test: str, entry_point: str):
    """Return (probe_expr_ast, call_node) for a test, or None if unsupported."""
    try:
        tree = ast.parse(test)
    except SyntaxError:
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return None
    expr = tree.body[0].test
    calls = [n for n in ast.walk(expr) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == entry_point]
    if len(calls) != 1:
        return None
    call = calls[0]
    if any(_lit(a) is _SKIP for a in call.args) or any(k.arg is None or _lit(k.value) is _SKIP for k in call.keywords):
        return None
    probe = call
    # Keep a wrapper like set(f(x)) or sorted(f(x)) when the test compares that side.
    if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and isinstance(expr.ops[0], ast.Eq):
        for side in (expr.left, expr.comparators[0]):
            if call in list(ast.walk(side)) and _lit(side) is _SKIP:
                probe = side
    return probe, call


def candidate_exprs(task: dict, n_candidates: int = 30, seed: int = 0) -> list[str]:
    rng = random.Random(f"{seed}-{task['task_id']}")
    probes = [p for p in (_probe(t, task["entry_point"]) for t in task["tests"]) if p]
    originals = set()
    for t in task["tests"]:
        p = _probe(t, task["entry_point"])
        if p:
            originals.add(ast.unparse(p[0]))
    out, seen = [], set()
    for _ in range(n_candidates * 3):
        if not probes or len(out) >= n_candidates:
            break
        probe, call = rng.choice(probes)
        probe = copy.deepcopy(probe)
        new_call = next(n for n in ast.walk(probe) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == call.func.id
                        and ast.dump(n) == ast.dump(call))
        values = [_lit(a) for a in new_call.args]
        idx = list(range(len(values)))
        to_mutate = set(rng.sample(idx, rng.randint(1, len(idx)))) if idx else set()
        new_call.args = [ast.parse(repr(mutate(v, rng) if i in to_mutate else v), mode="eval").body for i, v in enumerate(values)]
        s = ast.unparse(probe)
        if s not in seen and s not in originals:
            seen.add(s)
            out.append(s)
    return out


REFERENCE_RUNNER = r'''
import json, signal, ast
__SETUP__
__REF__

def _alarm(*_):
    raise TimeoutError()
signal.signal(signal.SIGALRM, _alarm)
out = []
for e in json.loads(__EXPRS__):
    signal.setitimer(signal.ITIMER_REAL, 0.5)
    try:
        v = eval(e)
        r = repr(v)
        ok = len(r) < 2000 and ast.literal_eval(r) == v
        out.append(r if ok else None)
    except BaseException:
        out.append(None)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
print("RESULTS:" + json.dumps(out))
'''


def make_fresh_tests(task: dict, n: int = 5, seed: int = 0) -> list[str]:
    exprs = candidate_exprs(task, seed=seed)
    if not exprs:
        return []
    script = (REFERENCE_RUNNER.replace("__SETUP__", "\n".join(task.get("test_imports", [])))
              .replace("__REF__", task["reference"])
              .replace("__EXPRS__", repr(json.dumps(exprs))))
    res = run_code(script, timeout_s=20)
    line = next((l for l in res.stdout.splitlines() if l.startswith("RESULTS:")), None)
    if line is None:
        return []
    results = json.loads(line[len("RESULTS:"):])
    pairs = [(f"assert __rlvr_eq({e}, {r})", r) for e, r in zip(exprs, results) if r is not None]
    # Prefer variety in expected values: a fresh test whose answer equals every other
    # answer (e.g. always False) catches little.
    rng = random.Random(f"pick-{seed}-{task['task_id']}")
    rng.shuffle(pairs)
    by_answer: dict[str, list[str]] = {}
    for t, r in pairs:
        by_answer.setdefault(r, []).append(t)
    picked = []
    while len(picked) < n and any(by_answer.values()):
        for k in list(by_answer):
            if by_answer[k] and len(picked) < n:
                picked.append(by_answer[k].pop())
    return picked
