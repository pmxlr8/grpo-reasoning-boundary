"""GRPO with TRL on the training problems, from the base model or from an SFT adapter.

Each optimizer step samples G completions for each of P prompts (G * P completions in total).
Every --eval_every steps we decode the validation set greedily to record a learning curve.
The final adapter is kept; no checkpoint is selected on validation accuracy.

    python src/grpo.py --seed 1 --out results/base_rl_s1
    python src/grpo.py --init_adapter results/sft200_s1/adapter --seed 1 --out results/sft200_rl_s1
"""
import argparse
import json
import os
import random
import time

import data
from prompting import messages, render
from reward import REWARDS, parse_answer

ap = argparse.ArgumentParser()
ap.add_argument('--init_adapter', default=None, help='SFT adapter to continue (default: fresh LoRA on the base model)')
ap.add_argument('--steps', type=int, default=200)
ap.add_argument('--G', type=int, default=8, help='completions per prompt (group size)')
ap.add_argument('--P', type=int, default=4, help='prompts per optimizer step')
ap.add_argument('--lr', type=float, default=2e-5)
ap.add_argument('--temperature', type=float, default=1.0)
ap.add_argument('--beta', type=float, default=0.0, help='KL coefficient to the starting model')
ap.add_argument('--reward', default='format', choices=sorted(REWARDS))
ap.add_argument('--max_completion', type=int, default=128)
ap.add_argument('--eval_every', type=int, default=25)
ap.add_argument('--val_limit', type=int, default=0, help='use only the first validation problems (smoke tests)')
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

import torch
from datasets import Dataset
from transformers import TrainerCallback, set_seed
from trl import GRPOConfig, GRPOTrainer

from model import add_lora, generate, half_dtype, load

set_seed(a.seed)
train = data.load('train')
random.Random(a.seed).shuffle(train)
ds = Dataset.from_list([{'prompt': messages(r['expression']), 'answer': r['answer']} for r in train])
val = data.load('val')[:a.val_limit or None]

model, tok = load()
model.train()
model, n_params = add_lora(model, a.init_adapter)
cuda = torch.cuda.is_available()
bf16 = cuda and half_dtype() == torch.bfloat16
val_texts = [render(tok, r['expression']) for r in val]
curve = []


class CachedGRPOTrainer(GRPOTrainer):
    """Sample the GRPO completions in eval mode.

    In train mode, gradient checkpointing switches off the KV cache, so TRL's generate call
    recomputes the whole sequence for every new token. Qwen2.5 and our LoRA have no dropout,
    so eval mode samples from the same distribution, only faster.
    """

    def _generate_and_score_completions(self, inputs):
        training = self.model.training
        self.model.eval()
        try:
            out = super()._generate_and_score_completions(inputs)
        finally:
            self.model.train(training)
        if training:
            # TRL files these metrics under 'eval' when the model is in eval mode. Move them back, so the
            # training log keeps reward and completion length. (With one update per batch and no KL term,
            # nothing else in that method depends on the mode.)
            for key, values in self._metrics['eval'].items():
                if key != 'num_tokens':
                    self._metrics['train'][key].extend(values)
            self._metrics['eval'].clear()
        return out


class ValCurve(TrainerCallback):
    """Greedy validation accuracy during training (a learning curve, not model selection)."""

    def evaluate(self, model, step):
        model.eval()
        outs = generate(model, tok, val_texts, max_new_tokens=a.max_completion, bs=100)
        model.train()
        ok = [parse_answer(o) == r['answer'] for o, r in zip(outs, val)]
        rec = {'step': step, 'acc': sum(ok) / len(ok),
               'format': sum(parse_answer(o) != -999999 for o in outs) / len(outs)}
        for kind in data.KINDS:
            ks = [k for k, r in zip(ok, val) if r['kind'] == kind]
            if ks:
                rec[kind] = sum(ks) / len(ks)
        curve.append(rec)
        print('[val]', json.dumps(rec), flush=True)

    def on_train_begin(self, args, state, control, model=None, **kw):
        self.evaluate(model, 0)

    def on_step_end(self, args, state, control, model=None, **kw):
        if state.global_step % a.eval_every == 0 and state.global_step < a.steps:
            self.evaluate(model, state.global_step)

    def on_train_end(self, args, state, control, model=None, **kw):
        self.evaluate(model, state.global_step)


cfg = GRPOConfig(
    output_dir=a.out, max_steps=a.steps, per_device_train_batch_size=a.G * a.P, gradient_accumulation_steps=1,
    num_generations=a.G, max_prompt_length=256, max_completion_length=a.max_completion,
    learning_rate=a.lr, lr_scheduler_type='constant_with_warmup', warmup_steps=10, max_grad_norm=1.0,
    temperature=a.temperature, top_p=1.0, top_k=None, repetition_penalty=1.0, beta=a.beta,
    loss_type='grpo', scale_rewards=True, num_iterations=1,
    fp16=cuda and not bf16, bf16=bf16, gradient_checkpointing=True,
    gradient_checkpointing_kwargs={'use_reentrant': False}, use_vllm=False, use_cpu=not cuda,
    logging_steps=5, save_strategy='no', report_to='none', remove_unused_columns=False, seed=a.seed)
trainer = CachedGRPOTrainer(model=model, args=cfg, processing_class=tok, train_dataset=ds,
                      reward_funcs=REWARDS[a.reward], callbacks=[ValCurve()])
if cuda:
    torch.cuda.reset_peak_memory_stats()
t0 = time.time()
trainer.train()
secs = time.time() - t0
model.save_pretrained(f'{a.out}/adapter')
stats = dict(vars(a), trainable_parameters=n_params, train_seconds=round(secs, 1), val_curve=curve,
             gpu=torch.cuda.get_device_name() if cuda else 'cpu',
             peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if cuda else None,
             log_history=trainer.state.log_history)
json.dump(stats, open(f'{a.out}/grpo_stats.json', 'w'), indent=1)
print(f'saved {a.out}/adapter after {secs / 60:.1f} min', flush=True)
