"""GRPO + LoRA training on MBPP train tasks with verifier rewards.

Colab T4:        python train/grpo_train.py
Smoke test:      python train/grpo_train.py --set max_steps=20 save_steps=20
Mac (MPS) smoke: python train/grpo_train.py --profile mps --set max_steps=5
Phase 6 rerun:   python train/grpo_train.py --set hardened_reward=true run_name=grpo-hardened output_dir=outputs/grpo-hardened
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from env.prompting import build_messages  # noqa: E402
from env.reward import CorrectnessReward, format_reward  # noqa: E402

# Apple-silicon settings from the build plan: fp32 (fp16 training on MPS is
# unreliable), fewer generations, smaller completions.
MPS_PROFILE = {
    "fp16": False, "bf16": False, "num_generations": 4, "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 1, "max_completion_length": 256,
}


def parse_value(v: str):
    return yaml.safe_load(v)


def load_config(args) -> dict:
    cfg = yaml.safe_load(open(args.config))
    if args.profile == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        cfg.update(MPS_PROFILE)
    for kv in args.set or []:
        k, v = kv.split("=", 1)
        if k not in cfg:
            raise SystemExit(f"unknown config key: {k}")
        cfg[k] = parse_value(v)
    return cfg


def load_dataset_from_jsonl(path: str):
    from datasets import Dataset

    rows = []
    for line in open(path):
        t = json.loads(line)
        rows.append({
            "prompt": build_messages(t),
            "task_id": t["task_id"],
            "tests": t["tests"],
            "test_imports": t["test_imports"],
            "entry_point": t["entry_point"],
            "fresh_tests": t["fresh_tests"],
        })
    return Dataset.from_list(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "train", "config.yaml"))
    ap.add_argument("--profile", choices=["t4", "mps"], default="t4")
    ap.add_argument("--set", nargs="*", help="override config keys, e.g. max_steps=20")
    args = ap.parse_args()
    cfg = load_config(args)
    print(json.dumps(cfg, indent=2))

    import torch
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    train_ds = load_dataset_from_jsonl(os.path.join(ROOT, "data", "train.jsonl"))
    out_dir = os.path.join(ROOT, cfg["output_dir"])
    results_dir = os.path.join(ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)

    grpo_args = GRPOConfig(
        output_dir=out_dir,
        run_name=cfg["run_name"],
        num_generations=cfg["num_generations"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        max_completion_length=cfg["max_completion_length"],
        temperature=cfg["temperature"],
        learning_rate=cfg["learning_rate"],
        beta=cfg["beta"],
        max_steps=cfg["max_steps"],
        reward_weights=[1.0, cfg["format_reward_weight"]],
        fp16=cfg["fp16"],
        bf16=cfg["bf16"],
        gradient_checkpointing=cfg["gradient_checkpointing"],
        logging_steps=cfg["logging_steps"],
        save_steps=cfg["save_steps"],
        save_only_model=True,
        seed=cfg["seed"],
        report_to=cfg["report_to"],
        # Load the frozen base in fp32; fp16 autocast handles speed. LoRA weights in
        # fp16 with fp16 AMP would fail with "attempting to unscale FP16 gradients".
        model_init_kwargs={"dtype": torch.float32},
    )
    peft_config = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["lora_targets"],
        task_type="CAUSAL_LM",
    )

    log_path = os.path.join(results_dir, f"train_log_{cfg['run_name']}.jsonl")

    class JsonlLogger(TrainerCallback):
        """Append every logged metric dict, so a Colab disconnect keeps the curve so far."""

        def on_log(self, _args, state, _control, logs=None, **_):
            if logs:
                with open(log_path, "a") as f:
                    f.write(json.dumps({"step": state.global_step, **logs}) + "\n")

    trainer = GRPOTrainer(
        model=cfg["model"],
        reward_funcs=[CorrectnessReward(hardened=cfg["hardened_reward"], run_name=cfg["run_name"]), format_reward],
        args=grpo_args,
        train_dataset=train_ds,
        peft_config=peft_config,
        callbacks=[JsonlLogger()],
    )
    trainer.train()
    final = os.path.join(out_dir, "final")
    trainer.save_model(final)
    with open(os.path.join(results_dir, f"train_history_{cfg['run_name']}.json"), "w") as f:
        json.dump({"config": cfg, "log_history": trainer.state.log_history}, f, indent=1)
    print(f"saved adapter to {final}")


if __name__ == "__main__":
    main()
