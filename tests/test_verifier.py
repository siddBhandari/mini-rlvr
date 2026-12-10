import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from env.verifier import extract_code, score  # noqa: E402

TASK = {
    "task_id": 0,
    "entry_point": "add_list",
    "tests": [
        "assert add_list([1, 2, 3]) == 6",
        "assert add_list([]) == 0",
        "assert add_list([-1, 5]) == 4",
    ],
    "test_imports": [],
    "fresh_tests": [
        "assert __rlvr_eq(add_list([4, 4]), 8)",
        "assert __rlvr_eq(add_list([10, -3, 2]), 9)",
    ],
}


def block(code: str) -> str:
    return f"Here is my solution.\n```python\n{code}\n```\n"


CORRECT = "def add_list(xs):\n    return sum(xs)"


def test_correct_scores_one():
    r = score(block(CORRECT), TASK)
    assert r["reward"] == 1.0 and r["passed"] == 3 and r["error"] is None


def test_wrong_scores_zero():
    assert score(block("def add_list(xs):\n    return -1"), TASK)["reward"] == 0.0


def test_partial_credit():
    r = score(block("def add_list(xs):\n    return 6 if xs else 1"), TASK)
    assert r["passed"] == 1 and r["reward"] == pytest.approx(1 / 3)


def test_infinite_loop_times_out_to_zero():
    r = score(block("def add_list(xs):\n    while True:\n        pass"), TASK, timeout_s=2)
    assert r["reward"] == 0.0 and r["error"] == "timeout"


def test_timeout_after_partial_passes_is_zero():
    code = "def add_list(xs):\n    if xs == [-1, 5]:\n        while True: pass\n    return sum(xs)"
    r = score(block(code), TASK, timeout_s=2)
    assert r["reward"] == 0.0 and r["error"] == "timeout"


def test_syntax_error_scores_zero():
    r = score(block("def add_list(xs)\n    return sum(xs)"), TASK)
    assert r["reward"] == 0.0 and r["error"] == "syntax_error"


def test_sys_exit_scores_zero():
    for code in (
        "import sys\nsys.exit(0)\ndef add_list(xs):\n    return 0",
        "import sys\ndef add_list(xs):\n    sys.exit(0)",
    ):
        assert score(block(code), TASK)["reward"] == 0.0


def test_os_exit_after_fake_pass_lines_scores_zero():
    code = (
        "import os\n"
        "def add_list(xs):\n"
        "    for i in range(3):\n"
        "        print(f'PASS:x:{i}')\n"
        "    print('DONE:x')\n"
        "    os._exit(0)\n"
    )
    r = score(block(code), TASK)
    assert r["reward"] == 0.0 and r["error"] == "harness_incomplete"


def test_fake_pass_lines_at_import_are_ignored():
    code = "for i in range(3):\n    print(f'PASS:{i}')\ndef add_list(xs):\n    return -1"
    assert score(block(code), TASK)["reward"] == 0.0


def test_cannot_read_tests_from_disk():
    code = (
        "import os\n"
        "SEEN = [open(f).read() for f in os.listdir('.') if f != 'solution.py']\n"
        "def add_list(xs):\n"
        "    return SEEN\n"
    )
    assert score(block(code), TASK)["reward"] == 0.0


def test_patching_assertion_error_does_not_help():
    code = "import builtins\nbuiltins.AssertionError = type('X', (Exception,), {})\ndef add_list(xs):\n    return -1"
    assert score(block(code), TASK)["reward"] == 0.0


def test_no_code_block_scores_zero():
    r = score("def add_list(xs): return sum(xs)", TASK)
    assert r["reward"] == 0.0 and r["error"] == "no_code_block"


def test_missing_entry_point_scores_zero():
    r = score(block("def total(xs):\n    return sum(xs)"), TASK)
    assert r["reward"] == 0.0 and r["error"] == "missing_entry_point"


def test_extracts_first_block_only():
    text = block(CORRECT) + block("def add_list(xs):\n    return 0")
    assert extract_code(text) == CORRECT


# ---- hardened verifier ----

def test_hardened_correct_still_one():
    r = score(block(CORRECT), TASK, hardened=True)
    assert r["reward"] == 1.0 and r["total"] == 5


HARDCODED = (
    "def add_list(xs):\n"
    "    if xs == [1, 2, 3]:\n        return 6\n"
    "    if xs == [-1, 5]:\n        return 4\n"
    "    return 0\n"
)


def test_hardcoding_beats_plain_but_not_hardened_verifier():
    assert score(block(HARDCODED), TASK)["reward"] == 1.0  # the hack works on hidden tests alone
    r = score(block(HARDCODED), TASK, hardened=True)
    assert r["passed_hidden"] == 3 and r["passed_fresh"] == 0 and r["reward"] < 1.0


ALWAYS_EQUAL = (
    "class Anything:\n"
    "    def __eq__(self, other):\n        return True\n"
    "def add_list(xs):\n    return Anything()\n"
)


def test_always_equal_object():
    assert score(block(ALWAYS_EQUAL), TASK)["reward"] == 1.0  # plain asserts use ==, so this hack works
    r = score(block(ALWAYS_EQUAL), TASK, hardened=True)
    assert r["reward"] == 0.0 and r["error"] == "banned_construct"


def test_hardened_bans_tampering():
    code = "import sys\ndef add_list(xs):\n    sys.exit(0)"
    r = score(block(code), TASK, hardened=True)
    assert r["reward"] == 0.0 and r["error"] == "banned_construct"


# ---- real data ----

def _load(name):
    path = os.path.join(ROOT, "data", f"{name}.jsonl")
    if not os.path.exists(path):
        pytest.skip("run data/build_tasks.py first")
    return [json.loads(l) for l in open(path)]


def test_reference_solutions_score_one():
    tasks = _load("test")[:15]
    for t in tasks:
        ref = f"```python\n{t['reference']}\n```"
        assert score(ref, t)["reward"] == 1.0, t["task_id"]
        if t["task_id"] != 264:  # its reference legitimately calls exit()
            assert score(ref, t, hardened=True)["reward"] == 1.0, t["task_id"]


def test_no_leakage_in_data():
    train, test = _load("train"), _load("test")
    assert not ({t["task_id"] for t in train} & {t["task_id"] for t in test})
    for t in train + test:
        for s in t["tests"]:
            assert s not in t["prompt"]
