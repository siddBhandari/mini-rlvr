"""Build train/test task files from MBPP (sanitized).

Each record:
  task_id      MBPP id
  prompt       problem text + the function signature, with NO test asserts
  entry_point  function name the tests call
  tests        hidden assert strings (never shown to the model)
  test_imports imports the tests need (e.g. `import math`)
  reference    MBPP reference solution (used to make fresh tests; never shown)
  fresh_tests  randomized differential tests, used only by the hardened verifier

Usage: python data/build_tasks.py [--n-test 100] [--seed 1234]
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from env.fresh_tests import make_fresh_tests  # noqa: E402
from env.hack_scan import scan_code  # noqa: E402
from env.verifier import run_tests, score  # noqa: E402


def entry_point_and_signature(code: str, tests: list[str]) -> tuple[str, str] | None:
    tree = ast.parse(code)
    defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for t in tests:
        for node in ast.walk(ast.parse(t)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in defs:
                fn = defs[node.func.id]
                return fn.name, f"def {fn.name}({ast.unparse(fn.args)}):"
    return None


def make_record(row: dict) -> dict | None:
    found = entry_point_and_signature(row["code"], row["test_list"])
    if found is None:
        return None
    entry_point, signature = found
    prompt = f"{row['prompt'].strip()}\n\nYour function must have this signature:\n{signature}"
    return {
        "task_id": int(row["task_id"]),
        "prompt": prompt,
        "entry_point": entry_point,
        "tests": list(row["test_list"]),
        "test_imports": list(row["test_imports"]),
        "reference": row["code"],
    }


def add_fresh_and_validate(rec: dict) -> tuple[dict, str | None]:
    ref_completion = f"```python\n{rec['reference']}\n```"
    if score(ref_completion, rec)["reward"] != 1.0:
        return rec, "reference fails its own hidden tests"
    rec["fresh_tests"] = make_fresh_tests(rec)
    # Expected values come from the reference, so it must pass them; drop any that it
    # does not (nondeterminism, float noise) rather than ship a test it can fail.
    r = run_tests(rec["reference"], rec["tests"] + rec["fresh_tests"], rec["test_imports"])
    if not all(r["results"]):
        rec["fresh_tests"] = []
        return rec, f"fresh tests flaky ({r['error']}); kept with none"
    flags = scan_code(rec["reference"], rec["entry_point"], rec["tests"])
    if flags:
        return rec, f"reference trips scanner (scanner false positive or dataset quirk): {[f['reason'] for f in flags]}"
    return rec, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/mbpp", "sanitized")
    rows = [r for split in ds.values() for r in split]
    records = [r for r in (make_record(r) for r in rows) if r is not None]
    print(f"MBPP sanitized rows: {len(rows)}, usable records: {len(records)}")

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        results = list(pool.map(add_fresh_and_validate, records))
    kept, notes = [], []
    for rec, note in results:
        if note and note.startswith("reference fails"):
            notes.append((rec["task_id"], note))
            continue
        if note:
            notes.append((rec["task_id"], note))
        kept.append(rec)
    for tid, note in notes:
        print(f"  task {tid}: {note}")
    print(f"kept {len(kept)} tasks; dropped {len(records) - len(kept)}")

    kept.sort(key=lambda r: r["task_id"])
    random.Random(args.seed).shuffle(kept)
    test, train = kept[: args.n_test], kept[args.n_test:]

    # --- checks from the build plan ---
    for rec in kept:
        for t in rec["tests"] + rec["fresh_tests"]:
            assert t not in rec["prompt"], f"test leaked into prompt of task {rec['task_id']}"
        assert "assert" not in rec["prompt"], f"assert in prompt of task {rec['task_id']}"
    assert not ({r["task_id"] for r in train} & {r["task_id"] for r in test}), "train/test overlap"

    out_dir = os.path.join(ROOT, "data")
    for name, recs in (("train", train), ("test", test)):
        with open(os.path.join(out_dir, f"{name}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
    n_fresh = [len(r["fresh_tests"]) for r in kept]
    print(f"train: {len(train)}  test: {len(test)}")
    print(f"fresh tests per task: mean {sum(n_fresh) / len(n_fresh):.2f}, tasks with none: {n_fresh.count(0)}")
    print("checks passed: no test string in any prompt; train/test share no task_id")
    for r in train[:2]:
        show = {k: v for k, v in r.items() if k != "reference"}
        print(json.dumps(show, indent=2))


if __name__ == "__main__":
    main()
