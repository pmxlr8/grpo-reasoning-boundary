#!/usr/bin/env bash
# Rebuild every table, figure and number in the report from the saved results (CPU only, about 2 minutes).
set -euo pipefail
cd "$(dirname "$0")/.."
python src/backfill_lenient.py results/*/passk_test.json
python src/failures.py --results results --out results/failures.json
python src/truncation.py results/base/passk_test_samples.jsonl.gz --out results/truncation.json
# 384-token evaluation of the base model: one file, or two halves when it was split over two GPUs.
python src/truncation.py results/base/passk_test_long*_samples.jsonl.gz --max_new 384 --out results/truncation_long.json
python src/analyze.py --results results --figures figures
python src/make_tables.py --results results --out report/tables.tex
echo "Tables in results/summary.md, figures in figures/, LaTeX inputs in report/."
