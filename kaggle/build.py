"""Pack src/, data/ and one job plan into a single Kaggle script, run.py.

The session has two T4 GPUs. Each plan has two queues of commands; queue i runs on GPU i.
All outputs go to /kaggle/working/results, which Kaggle keeps as the session output.

    python kaggle/build.py pilot
    kaggle kernels push -p kaggle/jobs/pilot --accelerator NvidiaTeslaT4
    kaggle kernels output <user>/p3-pilot -p results_kaggle/pilot
"""
import base64
import json
import sys
from pathlib import Path

from plans import PLANS

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = (ROOT / 'requirements.txt').read_text().split()

TEMPLATE = r'''
import base64, json, os, platform, subprocess, sys, time
from pathlib import Path

FILES = __FILES__
QUEUES = __QUEUES__
REQUIREMENTS = __REQS__

work = Path('/tmp/p3')
for name, b64 in FILES.items():
    path = work / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(b64))
out = Path('/kaggle/working/results')
(out / 'logs').mkdir(parents=True, exist_ok=True)
(work / 'results').symlink_to(out)
import tarfile
for archive in Path('/kaggle/input').rglob('*.tgz'):  # adapters from earlier runs, as results/<run>/adapter
    with tarfile.open(archive) as z:
        members = [m for m in z.getmembers() if m.name.startswith('results/') and '..' not in m.name]
        z.extractall('/kaggle/working', members=members)
        print('restored', len(members), 'files from', archive.name, flush=True)

subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'torchao'])
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *REQUIREMENTS], check=True)
subprocess.run([sys.executable, 'src/data.py', '--check'], cwd=work, check=True)
subprocess.run([sys.executable, '-c', 'from huggingface_hub import snapshot_download as s; s("Qwen/Qwen2.5-0.5B-Instruct")'], check=True)
import torch, importlib.metadata as md
env = {p: md.version(p) for p in ['torch', 'transformers', 'trl', 'peft', 'accelerate', 'datasets']}
env.update(python=platform.python_version(), cuda=torch.version.cuda,
           gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
json.dump(env, open(out / 'environment.json', 'w'), indent=1)
print(env, flush=True)

procs = []
for gpu, queue in enumerate(QUEUES):
    lines = ['cd /tmp/p3', 'export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1',
             f'export CUDA_VISIBLE_DEVICES={gpu % max(1, torch.cuda.device_count())}']
    for name, cmd in queue:
        lines += [f'echo "[$(date -u +%H:%M:%S)] gpu{gpu} start {name}"',
                  f'{cmd} > results/logs/{name}.log 2>&1; rc=$?',
                  f'echo "[$(date -u +%H:%M:%S)] gpu{gpu} end {name} rc=$rc"; tail -n 2 results/logs/{name}.log']
    script = work / f'queue{gpu}.sh'
    script.write_text('\n'.join(lines) + '\n')
    procs.append(subprocess.Popen(['bash', str(script)]))
    time.sleep(20)
codes = [p.wait() for p in procs]
print('queues finished', codes, flush=True)
'''


def build(name):
    plan = PLANS[name]
    files = {}
    for path in sorted(list(ROOT.glob('src/*.py')) + list(ROOT.glob('data/*.csv'))):
        files[str(path.relative_to(ROOT))] = base64.b64encode(path.read_bytes()).decode()
    code = (TEMPLATE.replace('__FILES__', repr(files)).replace('__QUEUES__', repr(plan['queues']))
            .replace('__REQS__', repr(REQUIREMENTS)))
    folder = ROOT / 'kaggle' / 'jobs' / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'run.py').write_text(code)
    meta = {'id': f'{plan["user"]}/p3-{name}', 'title': f'p3-{name}', 'code_file': 'run.py', 'language': 'python',
            'kernel_type': 'script', 'is_private': True, 'enable_gpu': True, 'enable_internet': True,
            'dataset_sources': plan.get('datasets', []), 'competition_sources': [], 'kernel_sources': []}
    (folder / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print(f'wrote {folder}/run.py with {len(files)} files and queues of',
          [len(q) for q in plan['queues']], 'jobs')


if __name__ == '__main__':
    build(sys.argv[1])
