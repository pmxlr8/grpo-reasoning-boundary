"""Model loading, LoRA setup and batched generation, shared by all scripts."""
import os

import torch

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
# Rank-8 LoRA on the query, value and output projections: 884,736 trainable parameters.
LORA = dict(r=8, lora_alpha=16, target_modules=['q_proj', 'v_proj', 'o_proj'], lora_dropout=0.0, bias='none')


def device():
    if os.environ.get('P3_DEVICE'):  # e.g. P3_DEVICE=cpu for a local smoke test
        return os.environ['P3_DEVICE']
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def half_dtype():
    """FP16 on a T4 (no BF16 support), BF16 on newer GPUs, FP32 off the GPU."""
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def load(adapter=None, merge=False):
    """Frozen base model, optionally with a LoRA adapter (merged for faster sampling)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=half_dtype(), attn_implementation='sdpa')
    model.to(device())
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        if merge:
            model = model.merge_and_unload()
    model.eval()
    return model, tok


def add_lora(model, init_adapter=None):
    """Attach a fresh LoRA (B = 0, so the model starts equal to the base) or continue one."""
    from peft import LoraConfig, PeftModel, get_peft_model
    if init_adapter:
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', **LORA))
    for p in model.parameters():
        if p.requires_grad:  # FP32 adapter weights for stable FP16 gradient scaling on a T4
            p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}', flush=True)
    return model, n


@torch.inference_mode()
def generate(model, tok, texts, max_new_tokens=128, bs=64, sample=False, temperature=1.0, top_p=1.0):
    """Greedy (sample=False) or sampled completions, one per input text, in input order."""
    if sample:
        kw = dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=0)
    else:
        kw = dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    outs = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], padding=True, add_special_tokens=False, return_tensors='pt').to(model.device)
        with torch.autocast('cuda', dtype=half_dtype(), enabled=torch.cuda.is_available()):
            ids = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                                 repetition_penalty=1.0, use_cache=True, **kw)
        outs += tok.batch_decode(ids[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
    return outs
