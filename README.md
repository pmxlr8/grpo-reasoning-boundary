# Does GRPO teach new solutions or sharpen old ones?

NYU Deep Learning, Fall 2026 · Project 3 · Pranjal Mishra (pm4084) and Devansh Vikram (dv2482)

Status: experiments in progress. Numbers and figures will be added as runs finish.

## Question

Yue et al. (NeurIPS 2025) report that reinforcement learning with verifiable rewards raises pass@1 but does not raise pass@k at large k: the base model, given enough samples, solves at least as many problems. We test this at small scale on Qwen2.5-0.5B-Instruct with multi-step integer arithmetic, where every answer can be checked exactly.

1. **Reproduction.** Does GRPO from the base model raise pass@1 while leaving pass@64 flat or lower?
2. **Extension.** Does the answer change when GRPO starts from supervised fine-tuning (SFT) on 50, 200 or 1,600 worked solutions? For each test problem we record whether GRPO solves something its starting model never solved in 64 samples.
3. **Controlled study.** With the number of completions per step fixed, does a larger GRPO group size help the model find rare correct solutions?

## Data

`src/data.py` generates six expression types with fixed seeds: `a + b`, `a - b`, `a * i`, `a + i * j`, `(a - b) * i` and `a * b - c`, where a, b and c are two-digit numbers and i and j are single digits. There are 400 training, 50 validation and 100 test problems of each type, and no expression appears in two splits. The CSV files in `data/` are the output of `python src/data.py`. Run `python src/data.py --check` to confirm that they match a fresh build.

## Method

| Part | Setting |
|---|---|
| Model | Qwen2.5-0.5B-Instruct, frozen, with rank-8 LoRA on query, value and output projections (884,736 trainable parameters) |
| Prompt | One fixed system prompt for training and testing ([src/prompting.py](src/prompting.py)) |
| SFT | n worked solutions from the training split, balanced over types, 150 steps of 16 sequences, learning rate 1e-4 |
| GRPO | TRL 0.18.1, 200 steps, 4 prompts x 8 completions per step, temperature 1.0, learning rate 2e-5, no KL term |
| Reward | 1 for a correct final answer, 0.1 for a well-formatted wrong answer, 0 otherwise. The parser is the one from the course starter kit |
| Evaluation | 64 samples per test problem at temperature 0.6 and top-p 0.95, plus one greedy answer. pass@k uses the unbiased estimator of Chen et al. (2021) |

## Code

| File | Purpose |
|---|---|
| [src/data.py](src/data.py) | Synthetic data and splits |
| [src/targets.py](src/targets.py) | Worked solutions used as SFT targets |
| [src/reward.py](src/reward.py) | Answer parser and rewards |
| [src/sft.py](src/sft.py) | SFT of a fresh LoRA |
| [src/grpo.py](src/grpo.py) | GRPO from the base model or an SFT adapter |
| [src/passk.py](src/passk.py) | Sampling and correct counts per test problem |
| [src/metrics.py](src/metrics.py) | pass@k estimator with tests |
| [src/analyze.py](src/analyze.py) | Tables and figures |
| [kaggle/](kaggle/) | Packs the code and a job plan into one Kaggle script that uses two T4 GPUs |

## Running

```bash
python -m pip install torch -r requirements.txt
python src/data.py --check
python src/metrics.py
python src/sft.py --n 200 --seed 1 --out results/sft200_s1
python src/grpo.py --init_adapter results/sft200_s1/adapter --seed 1 --out results/sft200_rl_s1
python src/passk.py --adapter results/sft200_rl_s1/adapter --out results/sft200_rl_s1/passk_test.json
python src/analyze.py --results results --figures figures
```

On Kaggle: `python kaggle/build.py pilot`, then `kaggle kernels push -p kaggle/jobs/pilot --accelerator NvidiaTeslaT4`.

## References

- Y. Yue et al. Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? NeurIPS 2025. [arXiv:2504.13837](https://arxiv.org/abs/2504.13837)
- T. Chu et al. SFT Memorizes, RL Generalizes. ICML 2025. [arXiv:2501.17161](https://arxiv.org/abs/2501.17161)
- Z. Shao et al. DeepSeekMath (GRPO). 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
- M. Chen et al. Evaluating Large Language Models Trained on Code (pass@k). 2021. [arXiv:2107.03374](https://arxiv.org/abs/2107.03374)
- E. J. Hu et al. LoRA. ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
