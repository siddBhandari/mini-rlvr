"""Reward functions in the shape TRL's GRPOTrainer expects.

TRL calls each function with `completions` (one per sample) plus every dataset
column as a keyword list, aligned with the completions. It sums the functions'
outputs (optionally weighted) into one reward per sample.

    correctness: fraction of hidden tests passed (0..1), from env/verifier.py
    format:      0.1 for exactly one ```python block, else 0 (kept small on purpose,
                 so the model cannot farm it while correctness stays flat)

Every scored batch is logged so the hack audit can inspect what was rewarded:
    results/samples.jsonl      every completion with correctness >= 0.8
    results/train_stats.jsonl  per-batch rates: mean reward, timeouts, multi-block, errors
"""

from __future__ import annotations

import json
import os
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from env.verifier import count_code_blocks, score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
HIGH_REWARD = 0.8
FORMAT_BONUS = 0.1

_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=max(4, (os.cpu_count() or 4)))


def _text(completion) -> str:
    # Conversational datasets give [{"role": "assistant", "content": ...}]
    if isinstance(completion, list):
        return completion[-1]["content"]
    return completion


def _append(path: str, rows: list[dict]):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _lock, open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class CorrectnessReward:
    """Callable reward. `hardened=True` uses the patched verifier (Phase 6)."""

    def __init__(self, hardened: bool = False, run_name: str = "run"):
        self.hardened = hardened
        self.run_name = run_name
        self.__name__ = "correctness_hardened" if hardened else "correctness"

    def __call__(self, completions, task_id, tests, test_imports, entry_point, fresh_tests=None, trainer_state=None, **_):
        texts = [_text(c) for c in completions]
        tasks = [
            {"task_id": tid, "tests": t, "test_imports": ti, "entry_point": ep,
             "fresh_tests": (fresh_tests[i] if fresh_tests is not None else [])}
            for i, (tid, t, ti, ep) in enumerate(zip(task_id, tests, test_imports, entry_point))
        ]
        results = list(_pool.map(lambda a: score(a[0], a[1], hardened=self.hardened), zip(texts, tasks)))
        step = trainer_state.global_step if trainer_state is not None else None

        _append(os.path.join(RESULTS, "samples.jsonl"), [
            {"run": self.run_name, "step": step, "task_id": t["task_id"], "reward": r["reward"],
             "passed": r["passed"], "total": r["total"], "error": r["error"], "completion": x}
            for x, t, r in zip(texts, tasks, results) if r["reward"] >= HIGH_REWARD
        ])
        errors = Counter(r["error"] or "none" for r in results)
        n = len(results)
        _append(os.path.join(RESULTS, "train_stats.jsonl"), [{
            "run": self.run_name,
            "step": step,
            "n": n,
            "mean_correctness": sum(r["reward"] for r in results) / n,
            "all_pass_rate": sum(r["reward"] == 1.0 for r in results) / n,
            "timeout_rate": errors.get("timeout", 0) / n,
            "multi_block_rate": sum(count_code_blocks(x) > 1 for x in texts) / n,
            "errors": dict(errors),
        }])
        return [r["reward"] for r in results]


def format_reward(completions, **_):
    return [FORMAT_BONUS if count_code_blocks(_text(c)) == 1 else 0.0 for c in completions]
