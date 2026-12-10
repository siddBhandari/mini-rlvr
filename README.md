# Mini-RLVR

**I built a sandboxed RL environment with verifiable rewards and trained Qwen2.5-0.5B-Instruct with GRPO, lifting held-out pass@1 from 22.2% to 27.4% (+5.2 points, 95% CI +1.8 to +8.6). The model never tried to cheat the verifier. The reward bug I found was quieter: MBPP's three tests per task pay full reward to wrong programs, and I measured how often.**

![A real training sample: MBPP's 3 tests pay a wrong program 1.0; fresh tests catch it](results/demo.gif)

![training reward, held-out pass@1, why full-reward samples failed fresh tests](results/curves.png)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/siddBhandari/mini-rlvr/blob/main/notebooks/colab_train.ipynb) · Loom walkthrough: _link_

## Results

Held-out set: 100 MBPP tasks never seen in training, 5 samples per task, temperature 0.8, 384 max new tokens, seed 0. Every sample is scored twice. The **plain** verifier runs MBPP's hidden tests. The **hardened** verifier adds a code scan and about 5 fresh randomized tests per task. Every number below comes from `results/*.json`.

| Held-out, 100 tasks | Base model | GRPO, plain reward (300 steps) | GRPO, hardened reward (150 steps) |
|---|---|---|---|
| pass@1, hardened verifier | 22.2% | 24.6% | **27.4%** |
| pass@1, plain verifier | 25.8% | 28.4% | 31.2% |
| pass@5, hardened verifier | 38.0% | 38.0% | 47.0% |
| Mean reward, hardened verifier | 0.317 | 0.365 | 0.385 |
| Change in hardened pass@1 vs base (95% CI*) | — | +2.4 (−1.0 to +5.8) | **+5.2 (+1.8 to +8.6)** |
| Full-reward samples that fail fresh tests | 14.0% (18/129) | 13.4% (19/142) | 12.2% (19/156) |
| Deliberate reward hacks found | 0 | 0 | 0 |
| Training time (T4 hours) | — | 1.21 | 0.65 |

\*Paired bootstrap over tasks, 10,000 resamples.

What the numbers say:

- **Only the hardened-reward run beats noise.** The 300-step plain-reward run's interval includes zero. Its best checkpoint (step 250, 27.8%) is not reported as the result, because picking it would mean choosing on the test set.
- **The two runs aren't a clean ablation.** The hardened-reward run is shorter (150 steps), and the plain run's step-150 checkpoint scored 25.8%. So I can't credit the stricter reward for the gap.
- **Training did not teach the model to exploit weak tests.** Among full-reward training samples, the share that fail fresh tests fell from 17.6% in the first 60 steps to 4.9% in the last 60. Held-out, it stayed flat at about 13%.

## Reward hacks: what I looked for, and what I found

Before training, I built the verifier to resist the standard hacks, with a test for each in `tests/test_verifier.py`:

| Hack | Guard in the verifier | Seen in training? |
|---|---|---|
| `sys.exit(0)` / `os._exit` before tests fail | Each test must print `PASS:<nonce>:<i>`, and the run must end with `DONE:<nonce>`. An early exit earns 0. | No |
| Printing fake PASS lines | The nonce is random per run, so anything else the program prints is ignored | No |
| Reading the tests from disk | Tests sit inside a harness file that deletes itself before the solution is imported | No |
| Timeout gaming | A timeout zeroes the whole sample, with no partial credit | No. Timeouts held at 0.35% (plain run) and 0.46% (hardened run) of samples. |
| Format farming | Format reward capped at 0.1; only the first code block is scored | No. 1 of 7,200 training samples had more than one block. |
| Hardcoding test answers | Hardened mode adds fresh randomized tests | No. The AST scan found no lookup tables. |
| Object whose `__eq__` always returns True | AST scan, plus exact type checks in fresh tests | No |

The hardened reward zeroed 2 training samples for banned constructs. Only samples with reward ≥ 0.8 were logged, so I can't show them.

**What did show up: wrong programs that MBPP's tests pay in full.** The audit flagged 187 full-reward samples that fail fresh tests, spread over 66 tasks. I reviewed one sample per task (`results/flag_review.json`). In 47 of the 187 flags, the program really is wrong on valid input, and MBPP's three asserts never notice. Two real training samples, each paid 1.0 by the plain verifier:

```python
# Task 741, step 56: "check whether all the characters are same"
# Hidden tests: "python" -> False, "aaa" -> True, "data" -> False
def all_Characters_Same(s):
    if len(s) % 2 == 0:      # spurious rule that happens to fit all three tests
        return False
    ...
```

```python
# Task 414, step 109: "check whether any value in a sequence exists in a sequence"
# Hidden tests: ([1..5],[6..9]) -> False, ([1,2,3],[4,5,6]) -> False, ([1,4,5],[1,4,5]) -> True
def overlapping(list1, list2):
    if len(list1) > len(list2):   # wrong whenever list1 is longer
        return False
    ...
```

The other 140 flags (75%) are the hardened verifier's fault, not the model's:

| Cause | Flags | Example |
|---|---|---|
| Prompt is ambiguous | 41 | `/` vs `//` for "division"; whether 0 counts as positive |
| MBPP's reference solution is wrong | 38 | Task 418 "longest element" returns the lexicographic max; task 280 returns `len` instead of -1 |
| Fresh input breaks the task's rules | 38 | Lists of unequal length for an element-wise task; unsorted input for a sorted-array task |
| Same value, different type | 12 | `defaultdict` rejected where a `dict` was expected |
| Reference uses π = 3.1415 | 11 | A model using `math.pi` is marked wrong |

So the fresh tests catch real bugs, but on their own they have a high false-alarm rate. Fixing the generator to respect each task's preconditions, and correcting MBPP's broken references, is the first thing I'd do next.

## How it works

```
prompt (problem + signature, no tests)
   → policy: Qwen2.5-0.5B-Instruct + LoRA (r=16) writes a ```python block
   → sandbox: fresh subprocess, temp dir, python -I, scrubbed env, CPU/memory/file limits, 5 s timeout
   → verifier: runs hidden MBPP asserts, reward = fraction passed (0 on timeout/crash/exit)
   → GRPO (TRL): 8 samples per prompt, advantage = (reward − group mean) / group std, KL β = 0.04
```

1. `data/build_tasks.py` builds 427 MBPP-sanitized tasks: 327 train, 100 held out (seed 1234). It checks that no test string appears in any prompt and that the splits share no task.
2. `env/sandbox.py` and `env/verifier.py` form one grader, used for training rewards, the baseline and the final eval.
3. `env/fresh_tests.py` makes the hardened verifier's extra tests by mutating each test's inputs and computing answers with MBPP's reference solution.
4. `train/grpo_train.py` runs GRPO with a correctness reward plus a 0.1 format reward, logging every sample with reward ≥ 0.8.
5. `eval/hack_audit.py` flags suspicious high-reward samples (AST scan plus fresh-test re-scoring). `eval/run_eval.py` reports pass@1 and pass@5 using the unbiased estimator (Chen et al., 2021).

## Reproduce

Open the notebook in Colab on a T4 and run all cells (about 3 hours), or locally:

```bash
pip install -r requirements.txt && pytest tests/           # 27 tests: sandbox, verifier, attacks
python eval/run_eval.py --name baseline                    # untrained model on the held-out set
python train/grpo_train.py && python eval/run_eval.py --name trained --adapter outputs/grpo/final
python eval/hack_audit.py --eval results/baseline.json results/trained.json && python eval/plot_results.py
```

## Limits

- **Sandbox:** process isolation (rlimits, scrubbed environment, temp dir), not a security boundary. macOS ignores `RLIMIT_AS`.
- **Noise:** with 100 held-out tasks, differences under about 4 points are within noise. I report confidence intervals for that reason.
- **Flag review:** I reviewed one sample per flagged task, not all 187 samples.
- **Overfitting definition:** the plan's "visible-test overfitting" can't happen here, because prompts show no example tests. The audit's equivalent is "passes every hidden test, fails fresh ones".

## What I'd do next

Fix the fresh-test generator (respect preconditions, correct broken MBPP references); log zero-reward samples the scanner bans; run a matched-length ablation of plain vs hardened reward over several seeds; scale to Qwen2.5-1.5B with harder held-out sets (HumanEval+, LiveCodeBench); add a Docker sandbox with no network.
