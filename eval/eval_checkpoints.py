"""Evaluate every saved checkpoint of a run on the held-out set (for the pass@1 curve).

Usage: python eval/eval_checkpoints.py --run grpo-plain --dir outputs/grpo [--n 5]
Writes results/ckpt_<run>_<step>.json; skips checkpoints already evaluated.
"""

import argparse
import glob
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="grpo-plain")
    ap.add_argument("--dir", default="outputs/grpo")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    ckpts = sorted(glob.glob(os.path.join(ROOT, args.dir, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[1]))
    if not ckpts:
        raise SystemExit(f"no checkpoints in {args.dir}")
    for ck in ckpts:
        step = int(re.search(r"checkpoint-(\d+)$", ck).group(1))
        name = f"ckpt_{args.run}_{step}"
        if os.path.exists(os.path.join(ROOT, "results", f"{name}.json")):
            print(f"skip {name} (exists)")
            continue
        print(f"=== {name} ===", flush=True)
        subprocess.run([sys.executable, os.path.join(ROOT, "eval", "run_eval.py"), "--name", name, "--adapter", ck,
                        "--n", str(args.n), "--batch-size", str(args.batch_size)], check=True)


if __name__ == "__main__":
    main()
