"""Supervised fine-tuning (SFT) of a fresh LoRA on n worked solutions.

Every run uses the same number of optimizer steps, so runs with different n see the same
number of training sequences (small n is repeated more often). The loss is next-token
cross-entropy on the completion tokens and the end-of-turn token. The prompt is masked.

    python src/sft.py --n 200 --seed 1 --out results/sft200_s1
"""
import argparse
import json
import math
import os
import random
import time

import torch

import data
from model import add_lora, device, half_dtype, load
from prompting import render
from targets import worked

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, required=True, help='number of training problems (balanced over the six kinds)')
ap.add_argument('--steps', type=int, default=150)
ap.add_argument('--bs', type=int, default=16, help='sequences per optimizer step')
ap.add_argument('--micro', type=int, default=8, help='sequences per forward pass')
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
random.seed(a.seed)
torch.manual_seed(a.seed)


def pick(rows, n, seed):
    """n training problems, as equal as possible across kinds, chosen with a fixed seed."""
    rng = random.Random(seed)
    chosen = []
    for j, kind in enumerate(data.KINDS):
        pool = sorted((r for r in rows if r['kind'] == kind), key=lambda r: r['id'])
        rng.shuffle(pool)
        chosen += pool[:n // len(data.KINDS) + (j < n % len(data.KINDS))]
    return chosen


rows = pick(data.load('train'), a.n, a.seed)
model, tok = load()
model.train()
model, n_params = add_lora(model)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
model.enable_input_require_grads()
eos = tok.convert_tokens_to_ids('<|im_end|>')
seqs = []
for r in rows:
    p = tok(render(tok, r['expression']), add_special_tokens=False)['input_ids']
    c = tok(worked(r['expression'], r['kind'], r['answer']), add_special_tokens=False)['input_ids'] + [eos]
    seqs.append((p + c, [-100] * len(p) + c))

dev = device()
cuda = dev == 'cuda'
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
warm = max(1, a.steps // 20)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
scaler = torch.amp.GradScaler('cuda', enabled=cuda and half_dtype() == torch.float16)


def batches():
    """Endless stream of batches: shuffle, walk through the data, repeat."""
    while True:
        order = seqs[:]
        random.shuffle(order)
        for i in range(0, len(order) - len(order) % a.bs or len(order), a.bs):
            yield order[i:i + a.bs]


stream, log, t0 = batches(), [], time.time()
if cuda:
    torch.cuda.reset_peak_memory_stats()
for step in range(1, a.steps + 1):
    batch, total = next(stream), 0.0
    for j in range(0, len(batch), a.micro):
        mb = batch[j:j + a.micro]
        L = max(len(x) for x, _ in mb)
        ids = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x, _ in mb], device=dev)
        lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in mb], device=dev)
        att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in mb], device=dev)
        with torch.autocast('cuda', dtype=half_dtype(), enabled=cuda):
            logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1), ignore_index=-100)
            loss = loss * len(mb) / len(batch)
        scaler.scale(loss).backward()
        total += loss.item()
        del logits
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    sched.step()
    log.append(round(total, 5))
    if step % 25 == 0 or step == a.steps:
        print(f'step {step}/{a.steps} loss {sum(log[-25:]) / len(log[-25:]):.4f}', flush=True)

model.save_pretrained(f'{a.out}/adapter')
stats = dict(vars(a), problems=[r['id'] for r in rows], trainable_parameters=n_params,
             train_seconds=round(time.time() - t0, 1), loss=log,
             gpu=torch.cuda.get_device_name() if cuda else dev,
             peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if cuda else None)
json.dump(stats, open(f'{a.out}/sft_stats.json', 'w'), indent=1)
print(f'saved {a.out}/adapter after {stats["train_seconds"]} s', flush=True)
