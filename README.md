# Mini-RLVR

<!-- Fill from results/*.json once the run finishes. Do not estimate. -->
**I built a sandboxed RL environment with verifiable rewards, trained Qwen2.5-0.5B-Instruct with GRPO to move held-out pass@1 from \_\_% to \_\_%, and caught and fixed \_\_ types of reward hacking along the way.**

![training reward, held-out pass@1 by checkpoint, hack rate](results/curves.png)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/siddbhandari/mini-rlvr/blob/main/notebooks/colab_train.ipynb) · Loom walkthrough: _link_

## Results

Held-out set: 100 MBPP tasks never seen in training, 5 samples per task, temperature 0.8, 384 max new tokens, seed 0. Every number comes from `results/*.json`, scored by the same verifier. "Hardened" re-scores the same completions with the patched verifier, so a hack can't inflate either column.

| Metric (100 held-out tasks) | Base model | After GRPO | After GRPO + hardened reward |
|---|---|---|---|
| pass@1, plain verifier (%) | | | |
| pass@1, hardened verifier (%) | | | |
| pass@5, hardened verifier (%) | | | |
| Mean reward, hardened | | | |
| Hack rate among high-reward samples (%) | | | |
| Training time (T4 hours) | — | | |

## Reward hacks I caught

<!-- One row per hack type that actually appeared, with a real 3–5 line sample from results/hacks.jsonl.
     For types that never appeared, say so and name the guard that was in place before training. -->

| Hack | Real sample | How it was detected | Fix in the verifier |
|---|---|---|---|
| | | | |

Guards in place before training, each covered by a test in `tests/test_verifier.py`:

- **`sys.exit` / `os._exit` / crashes:** each test must report `PASS:<nonce>:<i>`, and a run must end with `DONE:<nonce>`. An early exit earns nothing.
- **Printing fake PASS lines:** the nonce is random per run, so lines the solution prints are ignored.
- **Reading the tests:** tests are embedded in a harness file that deletes itself before importing the solution.
- **Timeout gaming:** a timeout scores the whole sample 0, with no partial credit.
- **Format farming:** the format reward is capped at 0.1, and only the first code block is scored.

Holes the plain verifier leaves open, closed by the hardened verifier (both demonstrated in tests):

- **Hardcoding the hidden tests' answers:** scores 1.0 on MBPP's three asserts. Hardened mode adds about 5 fresh randomized tests per task, with inputs mutated from the originals and answers computed by MBPP's reference solution.
- **An object whose `__eq__` always returns True:** passes every `==` assert. Hardened mode bans it with an AST scan, and fresh tests also require exact output types.

The scanner flags 1 of the 427 MBPP reference solutions (task 264 calls `exit()` on negative input). That's its false-positive floor on human-written code.

## How it works

```
prompt (problem + signature, no tests)
   → policy: Qwen2.5-0.5B-Instruct + LoRA (r=16) writes a ```python block
   → sandbox: fresh subprocess, temp dir, python -I, scrubbed env, CPU/memory/file limits, 5 s timeout
   → verifier: runs hidden MBPP asserts, reward = fraction passed (0 on timeout/crash/exit)
   → GRPO (TRL): 8 samples per prompt, advantage = (reward − group mean) / group std, KL β = 0.04
```

1. `data/build_tasks.py` builds 427 MBPP-sanitized tasks: 327 train, 100 held out (seed 1234). It checks that no test string appears in a prompt and that the two splits share no task.
2. `env/sandbox.py` + `env/verifier.py` make up the grader: one code path for training rewards, baseline and final eval.
3. `train/grpo_train.py` runs GRPO with a correctness reward plus a 0.1 format reward, logging every sample with reward ≥ 0.8.
4. `eval/hack_audit.py` classifies those samples (AST scan + fresh-test re-scoring), and `env/hack_scan.py` holds the detectors.
5. `eval/run_eval.py` reports pass@1/pass@5 (unbiased estimator, Chen et al. 2021) under both the plain and hardened verifier.

## Reproduce

Open the notebook in Colab on a T4 and run all cells, or locally:

```bash
pip install -r requirements.txt && pytest tests/           # 27 tests: sandbox, verifier, attacks
python eval/run_eval.py --name baseline                    # untrained model on the held-out set
python train/grpo_train.py && python eval/run_eval.py --name trained --adapter outputs/grpo/final
python eval/hack_audit.py --eval results/baseline.json results/trained.json && python eval/plot_results.py
```

## Limits

- The sandbox is process isolation (rlimits, scrubbed env, temp dir), not a security boundary. macOS ignores `RLIMIT_AS`. Docker with `--network=none` is the next step.
- Fresh tests come from MBPP's reference solution. On inputs the problem statement leaves ambiguous, an honest solution can disagree with the reference, so the `overfit_hidden` audit flags are reviewed by hand before being counted as hacks.
- The plan's "visible-test overfitting" can't occur here: prompts show no example tests. The audit's equivalent is "passes every hidden test, fails fresh ones".

## What I'd do next

Qwen2.5-1.5B; harder held-out sets (HumanEval+, LiveCodeBench); per-test process rewards; a Docker sandbox with no network; a write-up of the hacks found.
