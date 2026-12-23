# Sharpening or expanding? GRPO, group size and SFT warm starts on arithmetic

NYU CS-GY 6953 Deep Learning, Fall 2026 · Project 3 · Pranjal Mishra (pm4084), Devansh Vikram (dv2482)

Report: [report/main.pdf](report/main.pdf) · Results notebook: [notebooks/results.ipynb](notebooks/results.ipynb)

## Question

Yue et al. (NeurIPS 2025) report that reinforcement learning with verifiable rewards raises pass@1 but does not widen the set of problems a model can solve: sampled enough times, the base model solves as many or more. We test this on Qwen2.5-0.5B-Instruct and six types of integer arithmetic, where answers can be checked exactly, and ask:

1. **Reproduction.** Does GRPO from the base model raise pass@1 and lower pass@k at large k?
2. **Group size.** With 32 completions per step, does the GRPO group size G change the answer? Control runs separate G from the number of prompts per step P.
3. **SFT warm starts.** After SFT on 50, 200 or 1,600 worked solutions, does GRPO add problems the SFT model could not solve, especially on a held-out problem type?

## Findings

| Model (seeds) | Test pass@1 | Test pass@64 | Test coverage /600 | Held-out pass@64 |
|---|---:|---:|---:|---:|
| Base model, 128 tokens (1) | 0.171 | 0.835 | 501 | 0.230 |
| Base model, 384 tokens (1) | 0.313 | 0.975 | 585 | 0.920 |
| GRPO from base, G = 8, P = 4 (3) | 0.528 | 0.646 | 387 | 0.027 |
| GRPO from base, G = 16, P = 2 (2) | 0.909 | 0.966 | 580 | 0.460 |
| GRPO from base, G = 8, P = 2 (2) | 0.900 | 0.966 | 580 | 0.500 |
| GRPO from base, G = 4, P = 4 (2) | 0.700 | 0.814 | 488 | 0.265 |
| GRPO from base, G = 4, P = 2 (2) | 0.468 | 0.835 | 501 | 0.270 |
| SFT 50 (3) → + GRPO (3) | 0.943 → 0.961 | 0.967 → 0.977 | 580 → 586 | 0.610 → 0.737 |
| SFT 1600 (3) → + GRPO (3) | 0.976 → 0.973 | 0.992 → 0.986 | 595 → 591 | 0.853 → 0.800 |

All columns use the lenient rule (the last integer in the output). The G = 4, P = 4 and P = 2 rows mix one collapsed and one non-collapsed seed. G is the group size and P the number of prompts per step. Trained models are evaluated with 128 new tokens, which fewer than 1% of their samples reach. Full table with standard deviations and the strict scores: [results/summary.md](results/summary.md).

- **Q1 reproduces once the base model is measured fairly.** The base model ignores the `FINAL:` format, so the course parser scores it near zero and GRPO seems to expand everything. With the last-integer rule and 384 tokens, the base model solves 585 of 600 test problems and 92 of 100 held-out problems at least once. GRPO with G = 8 collapses to answer-only outputs (`FINAL: 2824`): it leads the base model only at k = 1 and 2 and covers 387 problems.
- **Q2: fewer prompts per step make the collapse less likely, but neither G nor P decides it alone.** With 32 completions per step, G = 4 and G = 8 collapse and G = 16 does not. The control G = 8, P = 2 behaves like G = 16. At G = 4, one of two seeds collapsed with P = 2 and with P = 4. Over 13 runs, collapse (more than 90% bare `FINAL:` lines) happened in 6 of 7 runs with 4 or 8 prompts per step and in 1 of 6 with 2. The runs that do not collapse match the 384-token base model at k = 64 (0.960 to 0.978, against 0.975) without clearly passing it.
- **Q3: GRPO helps a weak warm start and narrows a strong one.** On held-out three-digit problems, GRPO adds +0.127 ± 0.059 pass@64 (strict) after 50 SFT examples and −0.057 ± 0.038 after 1,600, with all three seeds on the same side in both cases. No trained model reaches the base model's held-out pass@64 of 0.920.

![pass@k, base vs GRPO](figures/base_vs_grpo.png)

## Data

`src/data.py` generates six expression types with fixed seeds: `a + b`, `a - b`, `a * i`, `a + i * j`, `(a - b) * i` and `a * b - c` (two-digit a, b, c; digits i, j in 2-9; non-negative answers). Each type has 400 training, 50 validation and 100 test problems. The held-out split has 100 problems `A * b - c` with a three-digit A. No model trains on this type. No expression appears in two splits. The CSV files in `data/` are the generator's output. `python src/data.py --check` rebuilds them and compares.

## Method

| Part | Setting |
|---|---|
| Model | Qwen2.5-0.5B-Instruct, frozen, rank-8 LoRA (alpha 16) on q, v, o projections: 884,736 trainable parameters |
| Prompt | One fixed system prompt for training and evaluation ([src/prompting.py](src/prompting.py)) |
| SFT | n in {50, 200, 1600} worked solutions ([src/targets.py](src/targets.py)), 150 AdamW steps of 16 sequences, lr 1e-4, cosine, loss on response tokens only |
| GRPO | TRL 0.18.1, 200 steps, G completions for each of P prompts per step: main G = 8, P = 4; group-size study G = 4, P = 8 and G = 16, P = 2; controls G = 8, P = 2 and G = 4, P = 2 or 4. Temperature 1.0, max 128 new tokens, lr 2e-5 constant after 10 warm-up steps, no KL, one update per batch, final adapter kept |
| Reward | 1 correct, 0.1 well-formatted but wrong, 0 unparseable (course Project 2 reward and parser) |
| Evaluation | 64 samples per problem at temperature 0.6, top-p 0.95, max 128 new tokens, plus one greedy answer. The base model is also evaluated with 384 new tokens, because 83% of its samples reach 128 (1.3% reach 384). Unbiased pass@k (Chen et al., 2021). Strict (course parser) and lenient (last integer) scoring |
| Seeds | 3 for the main study (base GRPO and every SFT size), 2 for the group-size study and the controls |

Validation data only produce learning curves. No checkpoint is selected on them.

## Setup

Python 3.11 or newer and a CUDA GPU for training (we used Tesla T4s on Kaggle). The analysis runs on a CPU.

```bash
python -m pip install torch -r requirements.txt    # transformers 4.52.4, trl 0.18.1, peft 0.15.2, accelerate 1.7.0, datasets 3.6.0
python -m pip install pytest matplotlib pandas jupyter
python -m pytest -q tests                           # data, worked solutions, parser, pass@k, failure classifier
```

## Reproducing

| What | Command | Time |
|---|---|---|
| All tables and figures from the saved results | `bash scripts/analyze.sh` | about 2 min on a CPU |
| Every training run and evaluation | `bash scripts/run_all.sh` | about 26 GPU hours on one T4 |
| One SFT + GRPO + evaluation chain | see below | about 50 min on one T4 |

```bash
python src/sft.py --n 200 --seed 1 --out results/sft200_s1
python src/grpo.py --init_adapter results/sft200_s1/adapter --seed 1 --out results/sft200_rl_s1
python src/passk.py --adapter results/sft200_rl_s1/adapter --out_dir results/sft200_rl_s1
```

We ran the experiments as Kaggle jobs on two T4 GPUs (one job per GPU). `python kaggle/build.py <plan>` packs `src/`, `data/` and a plan from [kaggle/plans.py](kaggle/plans.py) into one script. `kaggle kernels push -p kaggle/jobs/<plan> --accelerator NvidiaTeslaT4` runs it. The plans `pilot`, `stage2a`, `stage2b`, `stage3long`, `curves`, `deconf` and `psweep` are the jobs behind the report.

## Code

| File | Purpose |
|---|---|
| [src/data.py](src/data.py) | Data generator and splits |
| [src/targets.py](src/targets.py) | Worked solutions for SFT |
| [src/reward.py](src/reward.py) | Course parser, rewards and the lenient last-integer rule |
| [src/model.py](src/model.py) | Model loading, LoRA and batched generation |
| [src/sft.py](src/sft.py) | SFT of a fresh LoRA |
| [src/grpo.py](src/grpo.py) | GRPO from the base model or an SFT adapter |
| [src/passk.py](src/passk.py) | 64 samples per problem, correct counts under both rules |
| [src/metrics.py](src/metrics.py) | Unbiased pass@k |
| [src/failures.py](src/failures.py) | First wrong step of every wrong sample |
| [src/analyze.py](src/analyze.py), [src/make_tables.py](src/make_tables.py), [src/truncation.py](src/truncation.py) | Tables, figures and the numbers quoted in the report |
| [notebooks/results.ipynb](notebooks/results.ipynb) | Executed walk-through of every result (built by `notebooks/build_notebook.py`) |
| [report/](report/) | LaTeX source of the report. `tables.tex` and `numbers.tex` are generated |

## Saved results

`results/<run>/` holds, for each run, the LoRA adapter, `sft_stats.json` or `grpo_stats.json` (settings, time, loss or validation curve), `passk_<split>.json` (per-problem correct counts under both rules) and `passk_<split>_samples.jsonl.gz` (all 64 samples per problem). Run names: `base`, `sft{n}_s{seed}`, `{start}_rl_s{seed}` (GRPO, G = 8, P = 4), `base_rl_G{G}_s{seed}` (P = 32 / G) and `base_rl_G{G}p{P}_s{seed}`. `results/base/passk_test_long_a.json`, `_long_b.json` (two halves of the test split) and `passk_hard_long.json` are the 384-token evaluations of the base model. `results/logs_*` are the job logs, and `results/curves/` holds two repeated GRPO runs with per-step reward and length. The per-step training metrics of the stage-2 GRPO runs were not saved (a logging bug, since fixed in `src/grpo.py`). Training was not affected.

## Compute

Kaggle, two Tesla T4 GPUs per session, PyTorch 2.11 (CUDA 13.0), Python 3.13. One SFT run takes about 83 s, one GRPO run 11 to 24 min and one evaluation of 700 problems x 64 samples 6 to 45 min, depending on output length. The 384-token evaluation of the base model takes 3.4 GPU hours.

## References

- Y. Yue et al. Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? NeurIPS 2025. [arXiv:2504.13837](https://arxiv.org/abs/2504.13837)
- T. Chu et al. SFT Memorizes, RL Generalizes. ICML 2025. [arXiv:2501.17161](https://arxiv.org/abs/2501.17161)
- Z. Shao et al. DeepSeekMath (GRPO). 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
- M. Chen et al. Evaluating Large Language Models Trained on Code (pass@k). 2021. [arXiv:2107.03374](https://arxiv.org/abs/2107.03374)
- E. J. Hu et al. LoRA. ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- The answer parser and reward come from the NYU Deep Learning Fall 2026 Project 2 starter kit.
