#!/usr/bin/env bash
# Every training run and evaluation in the report, one after another on one GPU.
# About 26 GPU hours on a Tesla T4. We ran the same commands on Kaggle, split into the jobs in
# kaggle/plans.py (two T4 GPUs per session). Results go to results/<run>/.
set -euo pipefail
cd "$(dirname "$0")/.."
python src/data.py --check

# Base model: 128-token budget (main) and 384-token budget (truncation check).
python src/passk.py --splits test,hard --out_dir results/base
python src/passk.py --splits test --max_new 384 --batch 512 --tag long --out_dir results/base
python src/passk.py --splits hard --max_new 384 --batch 512 --tag long --out_dir results/base

for seed in 1 2 3; do
  # GRPO from the base model, G = 8 (main study).
  python src/grpo.py --seed $seed --out results/base_rl_s$seed
  python src/passk.py --adapter results/base_rl_s$seed/adapter --out_dir results/base_rl_s$seed
  # SFT warm starts and GRPO from each.
  for n in 50 200 1600; do
    python src/sft.py --n $n --seed $seed --out results/sft${n}_s$seed
    python src/passk.py --adapter results/sft${n}_s$seed/adapter --out_dir results/sft${n}_s$seed
    python src/grpo.py --init_adapter results/sft${n}_s$seed/adapter --seed $seed --out results/sft${n}_rl_s$seed
    python src/passk.py --adapter results/sft${n}_rl_s$seed/adapter --out_dir results/sft${n}_rl_s$seed
  done
done

# Group-size study: 32 completions per step, G x P = 32.
for seed in 1 2; do
  for G in 4 16; do
    python src/grpo.py --seed $seed --G $G --P $((32 / G)) --out results/base_rl_G${G}_s$seed
    python src/passk.py --adapter results/base_rl_G${G}_s$seed/adapter --out_dir results/base_rl_G${G}_s$seed
  done
done

# Controls: prompts per step P at a fixed G (G = 8, P = 2; G = 4, P = 2 and P = 4).
for seed in 1 2; do
  for GP in 8:2 4:2 4:4; do
    G=${GP%:*}; P=${GP#*:}
    python src/grpo.py --seed $seed --G $G --P $P --out results/base_rl_G${G}p${P}_s$seed
    python src/passk.py --adapter results/base_rl_G${G}p${P}_s$seed/adapter --out_dir results/base_rl_G${G}p${P}_s$seed
  done
done

# Training curves (repeat of base_rl_G4_s1 and base_rl_G16_s1 with per-step metrics).
python src/grpo.py --seed 1 --G 16 --P 2 --out results/curves/G16_s1
python src/grpo.py --seed 1 --G 4 --P 8 --out results/curves/G4_s1

# Analysis (CPU).
bash scripts/analyze.sh
