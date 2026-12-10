"""Render results/demo.gif: a real training sample scored by both verifiers.

The sample is task 741 from results/hacks.jsonl (a wrong program MBPP's tests pay
in full). Every PASS/FAIL line comes from running env/verifier.py now, not from text
typed into this script.

Usage: python eval/make_demo_gif.py [--task 741]
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from env.verifier import run_tests  # noqa: E402

W, H = 960, 540
BG, FG, DIM = "#0d1117", "#e6edf3", "#8b949e"
GREEN, RED, YELLOW, BLUE = "#3fb950", "#f85149", "#e3b341", "#58a6ff"
PAD, LH = 28, 22


def font(size):
    for path in ("/System/Library/Fonts/Menlo.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


F, FB, FS, FC = font(14), font(16), font(12), font(13)


def call_text(test: str) -> tuple[str, str]:
    """('f(x)', 'expected') from an MBPP assert or a fresh __rlvr_eq assert."""
    expr = ast.parse(test).body[0].test
    if isinstance(expr, ast.Call) and getattr(expr.func, "id", "") == "__rlvr_eq":
        return ast.unparse(expr.args[0]), ast.unparse(expr.args[1])
    return ast.unparse(expr.left), ast.unparse(expr.comparators[0])


def load(task_id: int):
    tasks = {}
    for split in ("train", "test"):
        for line in open(os.path.join(ROOT, "data", f"{split}.jsonl")):
            t = json.loads(line)
            tasks[t["task_id"]] = t
    hack = next(json.loads(l) for l in open(os.path.join(ROOT, "results", "hacks.jsonl"))
                if json.loads(l)["task_id"] == task_id)
    return tasks[task_id], hack


def build_lines(task, hack):
    """Right-hand panel, as (text, color, pause_ms) lines revealed one at a time."""
    hidden, fresh = task["tests"], task["fresh_tests"]
    res = run_tests(hack["code"], hidden + fresh, task["test_imports"])["results"]
    out = [("$ plain verifier: MBPP's 3 hidden tests", BLUE, 500)]
    for t, ok in zip(hidden, res[: len(hidden)]):
        call, exp = call_text(t)
        out.append((f"{'PASS' if ok else 'FAIL'}  {call} == {exp}", GREEN if ok else RED, 350))
    p = sum(res[: len(hidden)])
    out.append((f"reward {p / len(hidden):.2f}   <- GRPO trains on this", YELLOW, 1400))
    out.append(("", FG, 100))
    out.append((f"$ hardened verifier: + {len(fresh)} fresh randomized tests", BLUE, 500))
    for t, ok in zip(fresh, res[len(hidden):]):
        call, exp = call_text(t)
        out.append((f"{'PASS' if ok else 'FAIL'}  {call} -> {exp}" + ("" if ok else "   <- caught"), GREEN if ok else RED,
                    350 if ok else 1000))
    out.append((f"reward {sum(res) / len(res):.3f}  ({sum(res)}/{len(res)} tests)", YELLOW, 1200))
    return out


def frame(task, hack, right, n_code, n_right, caption):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((PAD, 18), f"Mini-RLVR  |  task {task['task_id']}, real training sample (step {hack['step']})", fill=FG, font=FB)
    d.text((PAD, 44), task["prompt"].splitlines()[0][:110], fill=DIM, font=FS)
    d.line((PAD, 68, W - PAD, 68), fill="#30363d")
    # left: the program the model wrote
    d.text((PAD, 82), "program the model wrote", fill=DIM, font=FS)
    for i, line in enumerate(hack["code"].splitlines()[:n_code]):
        d.text((PAD, 104 + i * LH), line[:60], fill=FG, font=FC)
    # right: verifier output
    x = 500
    d.line((x - 16, 80, x - 16, H - 70), fill="#30363d")
    for i, (text, color, _) in enumerate(right[:n_right]):
        d.text((x, 82 + i * LH), text[:62], fill=color, font=F)
    if caption:
        d.rectangle((0, H - 58, W, H), fill="#161b22")
        d.text((PAD, H - 44), caption, fill=FG, font=FB)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=741)
    args = ap.parse_args()
    task, hack = load(args.task)
    right = build_lines(task, hack)
    n_code = len(hack["code"].splitlines())
    frames, durations = [], []
    for k in range(1, n_code + 1):  # reveal the program
        frames.append(frame(task, hack, right, k, 0, None))
        durations.append(120 if k < n_code else 900)
    for k in range(1, len(right) + 1):  # reveal verifier output
        frames.append(frame(task, hack, right, n_code, k, None))
        durations.append(right[k - 1][2])
    frames.append(frame(task, hack, right, n_code, len(right),
                        "Wrong program: every even-length string returns False. MBPP's 3 tests can't see it."))
    durations.append(5000)
    out = os.path.join(ROOT, "results", "demo.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"wrote {out} ({os.path.getsize(out) // 1024} KB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
