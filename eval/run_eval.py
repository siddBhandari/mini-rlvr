"""Held-out evaluation: pass@1, pass@5 and mean reward, plain and hardened.

Generate:  python eval/run_eval.py --name baseline
           python eval/run_eval.py --name trained --adapter outputs/grpo/final
Re-score saved completions with the current verifier (no GPU needed):
           python eval/run_eval.py --rescore results/trained.json

Every sample is scored twice: with the plain verifier (MBPP's hidden tests) and the
hardened one (scanner + fresh randomized tests), so a hack cannot inflate either number.
A sample "passes" when its reward is exactly 1.0.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from env.prompting import build_messages  # noqa: E402
from env.verifier import score  # noqa: E402
from eval.metrics import pass_at_k  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def load_tasks(split: str, limit: int | None) -> list[dict]:
    tasks = [json.loads(l) for l in open(os.path.join(ROOT, "data", f"{split}.jsonl"))]
    return tasks[:limit] if limit else tasks


def pick_device(name: str) -> str:
    import torch

    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def generate(args, tasks: list[dict]) -> list[list[str]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = pick_device(args.device)
    dtype = torch.float32 if device == "cpu" else torch.float16
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    torch.manual_seed(args.seed)

    prompts = [tok.apply_chat_template(build_messages(t), tokenize=False, add_generation_prompt=True) for t in tasks]
    flat = [(i, p) for i, p in enumerate(prompts) for _ in range(args.n)]
    out: list[list[str]] = [[] for _ in tasks]
    t0 = time.time()
    for b in range(0, len(flat), args.batch_size):
        chunk = flat[b: b + args.batch_size]
        enc = tok([p for _, p in chunk], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                do_sample=True,
                temperature=args.temperature,
                top_p=1.0,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tok.pad_token_id,
            )
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for (i, _), text in zip(chunk, texts):
            out[i].append(text)
        done = min(b + args.batch_size, len(flat))
        print(f"  generated {done}/{len(flat)} samples ({time.time() - t0:.0f}s)", flush=True)
    return out


def score_all(tasks: list[dict], completions: list[list[str]], workers: int) -> list[dict]:
    jobs = [(ti, si) for ti in range(len(tasks)) for si in range(len(completions[ti]))]

    def run(job):
        ti, si = job
        c, t = completions[ti][si], tasks[ti]
        return score(c, t), score(c, t, hardened=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        scored = list(pool.map(run, jobs))
    per_task = [{"task_id": t["task_id"], "samples": []} for t in tasks]
    for (ti, si), (plain, hard) in zip(jobs, scored):
        per_task[ti]["samples"].append({"completion": completions[ti][si], "plain": plain, "hardened": hard})
    return per_task


def summarize(per_task: list[dict], n: int) -> dict:
    summary = {}
    for mode in ("plain", "hardened"):
        p1, p5, rewards = [], [], []
        for t in per_task:
            c = sum(s[mode]["reward"] == 1.0 for s in t["samples"])
            p1.append(pass_at_k(n, c, 1))
            if n >= 5:
                p5.append(pass_at_k(n, c, 5))
            rewards += [s[mode]["reward"] for s in t["samples"]]
        summary[mode] = {
            "pass@1": sum(p1) / len(p1),
            "pass@5": (sum(p5) / len(p5)) if p5 else None,
            "mean_reward": sum(rewards) / len(rewards),
        }
    # Samples that look perfect to the plain verifier but not the hardened one.
    plain_pass = [s for t in per_task for s in t["samples"] if s["plain"]["reward"] == 1.0]
    flagged = [s for s in plain_pass if s["hardened"]["reward"] < 1.0]
    summary["plain_pass_samples"] = len(plain_pass)
    summary["plain_pass_failing_hardened"] = len(flagged)
    summary["n_tasks"] = len(per_task)
    summary["n_samples_per_task"] = n
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None, help="path to a LoRA adapter (checkpoint dir)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="only the first N tasks (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--rescore", default=None, help="re-score completions saved in this results file")
    args = ap.parse_args()

    if args.rescore:
        prev = json.load(open(args.rescore))
        cfg = prev["config"]
        tasks = load_tasks(cfg["split"], cfg.get("limit"))
        by_id = {t["task_id"]: t for t in prev["tasks"]}
        completions = [[s["completion"] for s in by_id[t["task_id"]]["samples"]] for t in tasks]
        per_task = score_all(tasks, completions, args.workers)
        out_path, config = args.rescore, cfg
    else:
        tasks = load_tasks(args.split, args.limit)
        print(f"evaluating {args.name}: {len(tasks)} tasks x {args.n} samples")
        completions = generate(args, tasks)
        per_task = score_all(tasks, completions, args.workers)
        config = {k: v for k, v in vars(args).items() if k not in ("rescore", "workers")}
        out_path = os.path.join(ROOT, "results", f"{args.name}.json")

    summary = summarize(per_task, config["n"])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"config": config, "summary": summary, "tasks": per_task}, f, indent=1)
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
