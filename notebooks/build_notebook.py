"""Writes notebooks/results.ipynb. Run it, then execute the notebook:

    python notebooks/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb
"""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Results notebook\n\nEvery number and figure in the report, recomputed from the saved files in `results/`. "
       "No GPU is needed. The models and samples were produced on Kaggle with the commands in `scripts/run_all.sh` "
       "(job plans in `kaggle/plans.py`)."),
    code("import gzip, json, re, sys\nfrom collections import Counter\nfrom pathlib import Path\n"
         "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
         "sys.path.insert(0, str(ROOT / 'src'))\n"
         "import pandas as pd\nfrom IPython.display import Image, Markdown, display\n"
         "import data\nfrom metrics import pass_at_k\nfrom failures import classify\nfrom targets import worked\n"
         "R = ROOT / 'results'\n"
         "def samples(run, split='test'):\n"
         "    with gzip.open(R / run / f'passk_{split}_samples.jsonl.gz', 'rt') as f:\n"
         "        return [json.loads(l) for l in f]"),
    md("## 1. Data\n\nSix expression types with 400 / 50 / 100 train / validation / test problems each, plus 100 held-out "
       "problems with a three-digit first factor. The splits are rebuilt from the seed and compared with the saved CSV files."),
    code("built = data.build()\n"
         "for name, rows in built.items():\n"
         "    assert [r['expression'] for r in rows] == [r['expression'] for r in data.load(name)]\n"
         "pd.DataFrame({name: Counter(r['kind'] for r in rows) for name, rows in built.items()}).fillna(0).astype(int)"),
    code("print(worked('88 * 36 - 93', 'prod', 3075))"),
    md("## 2. pass@k estimator\n\nFrom n samples with c correct, pass@k = 1 - C(n-c, k) / C(n, k) (Chen et al., 2021)."),
    code("from math import comb\nfor n, c, k in [(64, 1, 1), (64, 1, 64), (64, 10, 8)]:\n"
         "    print(n, c, k, round(pass_at_k(n, c, k), 4), round(1 - comb(n - c, k) / comb(n, k), 4))"),
    md("## 3. Main table\n\nMeans and standard deviations over seeds (`results/summary.md`, written by `src/analyze.py`)."),
    code("display(Markdown((R / 'summary.md').read_text()))"),
    md("## 4. Q1: GRPO from the base model\n\nThe base model fails the course format, so the strict parser scores it near zero. "
       "The lenient rule (last integer in the output) shows that the base model solves more problems at large k than GRPO with G = 8."),
    code("display(Image(str(ROOT / 'figures' / 'base_vs_grpo.png')))"),
    code("def summ(name, ps, rule='c_lenient'):\n"
         "    return {'run': name, 'pass@1': sum(pass_at_k(p['n'], p[rule], 1) for p in ps) / len(ps),\n"
         "            'pass@64': sum(pass_at_k(p['n'], p[rule], 64) for p in ps) / len(ps),\n"
         "            'coverage': sum(p[rule] > 0 for p in ps)}\n"
         "def row(run, split='test', rule='c_lenient'):\n"
         "    return summ(run, json.load(open(R / run / f'passk_{split}.json'))['problems'], rule)\n"
         "pd.DataFrame([row(r) for r in ['base', 'base_rl_s1', 'base_rl_s2', 'base_rl_s3', 'base_rl_G4_s1', 'base_rl_G4_s2',\n"
         "                               'base_rl_G16_s1', 'base_rl_G16_s2']]).round(3)"),
    md("The base model with 384 new tokens. The 600 test problems were evaluated in two halves, one per GPU."),
    code("long = sum((json.load(open(R / 'base' / f'passk_test_long_{h}.json'))['problems'] for h in 'ab'), [])\n"
         "hard_long = json.load(open(R / 'base' / 'passk_hard_long.json'))['problems']\n"
         "pd.DataFrame([summ('base, 384 tokens, test', long), summ('base, 384 tokens, held-out', hard_long),\n"
         "              summ('base, 384 tokens, test, strict', long, 'c')]).round(3)"),
    md("Samples from each model for the same problem:"),
    code("for run in ['base', 'base_rl_s1', 'base_rl_G16_s1', 'sft200_s1']:\n"
         "    s = next(x for x in samples(run) if x['expression'] == '88 * 36 - 93')\n"
         "    print(f'--- {run}: {sum(s[\"correct\"])}/64 correct (strict)')\n"
         "    print(s['completions'][0][-300:])"),
    md("Share of base-model samples cut off by the token limit, at 128 and 384 tokens (`src/truncation.py`):"),
    code("json.load(open(R / 'truncation.json')) | json.load(open(R / 'truncation_long.json'))"),
    md("## 5. Q2: group size and the collapse\n\nWith G = 8 the completions shrink to one line after about 60 steps (pilot run log)."),
    code("lh = [h for h in json.load(open(R / 'base_rl_s1' / 'grpo_stats.json'))['log_history'] if 'reward' in h]\n"
         "pd.DataFrame([{k: h[k] for k in ('step', 'reward', 'completions/mean_length')} for h in lh]).iloc[::3].round(2)"),
    md("Control runs at a fixed G with fewer prompts per step P. G = 8 with P = 2 does not collapse, like G = 16 (also P = 2). "
       "At G = 4 one of two seeds collapses with P = 2 and with P = 4. A run counts as collapsed when more than 90% of its "
       "test samples are a bare FINAL line."),
    code("ao = re.compile(r'^\\s*FINAL:\\s*-?\\d+\\s*$')\n"
         "def answer_only(run):\n"
         "    return sum(bool(ao.match(c)) for s in samples(run) for c in s['completions']) / sum(len(s['completions']) for s in samples(run))\n"
         "runs = sorted(p.name for p in R.glob('base_rl*_s?'))\n"
         "pd.DataFrame([row(r) | {'answer-only share': answer_only(r)} for r in runs]).round(3)"),
    code("display(Image(str(ROOT / 'figures' / 'group_size.png')))\ndisplay(Image(str(ROOT / 'figures' / 'training.png')))"),
    md("## 6. Q3: SFT warm starts\n\nGRPO model minus its own SFT start, paired by seed."),
    code("d = json.load(open(R / 'paired_deltas.json'))\n"
         "pd.DataFrame({(ev, init): {k: v for k, v in x.items() if 'each' not in k} for ev, dd in d.items() "
         "for init, x in dd.items()}).T.round(3)"),
    code("display(Image(str(ROOT / 'figures' / 'sft_size.png')))\ndisplay(Image(str(ROOT / 'figures' / 'transitions.png')))"),
    md("## 7. Failure analysis\n\nEvery wrong sample is classified by its first false equation (`src/failures.py`)."),
    code("f = json.load(open(R / 'failures.json'))\n"
         "keys = ['base_rl_s1/test_prod', 'base_rl_G16_s1/test_prod', 'sft200_s1/test_prod', 'sft50_s1/hard', "
         "'sft50_rl_s1/hard', 'sft1600_s1/hard', 'sft1600_rl_s1/hard']\n"
         "pd.DataFrame({k: f[k]['share_of_wrong'] for k in keys}).T.fillna(0).round(3)"),
    code("ex = Counter()\nfor s in samples('sft1600_s1', 'hard'):\n"
         "    for c in s['completions']:\n"
         "        cat = classify(c, s['answer'])\n"
         "        if cat not in ('correct',) and ex[cat] < 1:\n"
         "            ex[cat] += 1\n"
         "            print(f'--- {cat}: {s[\"expression\"]} = {s[\"answer\"]}')\n"
         "            print(c)"),
    code("display(Image(str(ROOT / 'figures' / 'failures.png')))"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, 'notebooks/results.ipynb')
print('wrote notebooks/results.ipynb')
