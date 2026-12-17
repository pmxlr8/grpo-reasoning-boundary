# Team plan

Due December 22, 2026 at 11:59 p.m. ET. One of us uploads the PDF to Brightspace. The report must say who did what, so tick items here as you finish them.

## Pranjal

- [x] Research question and experiment design
- [x] Data generator, SFT, GRPO, pass@k sampler and analysis code
- [ ] Pilot run on Kaggle (seed 1 of the main study)
- [ ] Main study and group-size study
- [ ] Report: method, results and discussion

## Devansh

### 1. Code review (by Dec 19)

Open a GitHub issue for anything wrong or unclear. Check:

- [ ] `src/data.py`: the six types match Project 2. `python src/data.py --check` passes. No expression is in two splits.
- [ ] `src/targets.py`: pick 10 rows from `data/train.csv` and check each worked solution by hand.
- [ ] `src/reward.py`: `parse_answer` is the same as the Project 2 starter kit.
- [ ] `src/metrics.py`: the pass@k formula matches Chen et al. (2021), Section 2.1. `python src/metrics.py` passes.
- [ ] `src/sft.py`: the loss covers only the answer tokens (prompt labels are -100). Every n gets the same 150 steps.
- [ ] `src/grpo.py`: 4 prompts x 8 completions per step. The final adapter is kept, with no checkpoint picked on validation.
- [ ] `src/passk.py`: 64 samples per problem at temperature 0.6, top-p 0.95. The greedy answer is stored too.

### 2. Related work (by Dec 20)

Draft about half a page for the report. Read:

- [ ] Yue et al., NeurIPS 2025, arXiv:2504.13837 (the result we reproduce)
- [ ] Chu et al., ICML 2025, arXiv:2501.17161 (SFT vs RL)
- [ ] Shao et al. 2024, arXiv:2402.03300 (GRPO)
- [ ] Chen et al. 2021, arXiv:2107.03374, Section 2.1 (pass@k estimator)

### 3. Seed repeats on your Kaggle account (Dec 19-20)

- [ ] Tell Pranjal how many GPU hours you have left this week (Kaggle > Settings > Quotas).
- [ ] Run the job file Pranjal sends after the pilot. Use the GPU T4 x2 accelerator.

### 4. Failure analysis (Dec 20-21)

- [ ] From the `*_samples.jsonl.gz` files, read the completions for problems that GRPO gained or lost. Sort the errors by type: wrong split, wrong partial product, wrong subtraction, format.
- [ ] Write one paragraph and pick 2 examples for the report.
