"""Checks before the runs. Usage: selftest.py [path to the released GHA repo, to compare quantizers]"""
import sys, json
import numpy as np
from common import load, DEV
import torch
from kvq import KV, Method, methods, per_channel, per_token
from data import test_windows, gsm8k, gsm8k_prompt

out = {}
torch.manual_seed(0)

# 1. quantizer against the released kv_quant.py (same groups, same rounding)
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
    import kv_quant
    x = torch.randn(300, 1024) * torch.rand(1024) * 3 + torch.randn(1024)
    out["per_channel vs released"] = (per_channel(x) - kv_quant._fake_quant_per_channel(x, 2, 128)).abs().max().item()
    out["per_token vs released"] = (per_token(x) - kv_quant._fake_quant_per_token(x, 2, 128)).abs().max().item()

tok, model = load()
kv = KV(model)
fits, med = np.load("results/gha_fits.npz"), np.load("results/medians.npz")
M = {m.name: m for m in methods(kv.L, kv.F, fits, med, rht_seeds=(0,), device=DEV, kv_both=True)}

# 2. transforms are exact round trips without quantization
x = torch.randn(64, kv.F, device=DEV)
for name in ("rht seed 0", "gha"):
    tf = M[name].v_tf[3]
    for block in (None, 128):
        out[f"round trip {name}, block {block}"] = (kv.inv(kv.fwd(x, tf, block), tf, block) - x).abs().max().item()

# 3. keys: a constant per-channel shift changes nothing under per-channel groups (relative to the key scale)
k = torch.randn(1, kv.KH, 300, kv.D, device=DEV) * 2 + 1
mk = torch.as_tensor(med["k"][3]).float().to(DEV)
shift = mk.reshape(kv.KH, kv.D)[None, :, None, :]
for name in ("direct", "K+V gha"):
    a = kv.quant_k(k, 3, M[name])
    b = kv.quant_k(k - shift, 3, M[name]) + shift
    out[f"key shift invariance {name} (max diff / max |k|)"] = ((a - b).abs().max() / k.abs().max()).item()

# 4. the rebuilt cache path gives the same logits as the model's own cache (no quantization)
w = torch.as_tensor(test_windows(tok, 1, 1280)[0])[None].to(DEV)
with torch.inference_mode():
    ref = model(input_ids=w, use_cache=False).logits[0, 1024:].float()
    kv.mode = "raw"
    model(input_ids=w[:, :1024], use_cache=False, logits_to_keep=1)
    kv.mode = "off"
    got = model(input_ids=w[:, 1024:], past_key_values=kv.cache(None), use_cache=True).logits[0].float()
out["cache path logits max diff"] = (ref - got).abs().max().item()
out["cache path argmax agreement"] = (ref.argmax(-1) == got.argmax(-1)).float().mean().item()

# 5. GSM8K: generation through the rebuilt bf16 cache matches plain generate on question 0
train = gsm8k("train")[:5]
shots = [(r["question"], r["answer"]) for r in train]
ids = gsm8k_prompt(tok, gsm8k("test")[0]["question"], shots).to(DEV)
with torch.inference_mode():
    plain = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=64, do_sample=False,
                           pad_token_id=tok.eos_token_id)[0, ids.shape[1]:]
    kv.mode = "raw"
    first = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].argmax(-1, keepdim=True)
    kv.mode = "off"
    o = model.generate(input_ids=first, past_key_values=kv.cache(None),
                       attention_mask=torch.ones(1, ids.shape[1] + 1, dtype=torch.long, device=DEV),
                       max_new_tokens=63, do_sample=False, pad_token_id=tok.eos_token_id)
    via = torch.cat([first[0], o[0, 1:]])
n = min(len(plain), len(via))
out["gsm8k cache path: same first 64 tokens"] = bool(torch.equal(plain[:n], via[:n]))
out["gsm8k prompt tokens (question 0)"] = int(ids.shape[1])
print(json.dumps(out, indent=1))
json.dump(out, open("results/selftest.json", "w"), indent=1)
