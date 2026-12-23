"""Attention-score error from 2-bit keys, q . (k_quant - k) / sqrt(d), with the 256 queries after the first test
window's 1024-token context. -> results/key_scores.json"""
import json, math
import numpy as np
from common import load, DEV
import torch
import transformers.models.qwen3.modeling_qwen3 as qm
from kvq import KV, Method, methods, _ORIG_ROPE
from data import test_windows

tok, model = load()
kv = KV(model)
fits, med = np.load("results/gha_fits.npz"), np.load("results/medians.npz")
M = {m.name: m for m in methods(kv.L, kv.F, fits, med, rht_seeds=(0,), device=DEV, kv_both=True)}
g = torch.Generator(); g.manual_seed(0)
s128 = (torch.randint(0, 2, (kv.D,), generator=g, dtype=torch.int64) * 2 - 1).float().to(DEV)
ph = [(torch.arange(kv.F, device=DEV), s128.repeat(kv.KH))] * kv.L
TESTS = {"direct": M["direct"], "rht PL": M["K+V rht seed 0"], "gha PL": M["K+V gha"], "rht PH": Method("x", ph, None, k_block=128)}
Q = {}
wrapped = qm.apply_rotary_pos_emb
def capq(q, k, cos, sin, *a, **kw):
    r = wrapped(q, k, cos, sin, *a, **kw)
    if capq.on:
        Q[kv.cur] = r[0].detach().float()
    return r
capq.on = False
qm.apply_rotary_pos_emb = capq
w = test_windows(tok, 1, 1280)[0]
ids = torch.as_tensor(w)[None].to(DEV)
out = {}
with torch.inference_mode():
    kv.mode = "raw"; model(input_ids=ids[:, :1024], use_cache=False, logits_to_keep=1); kv.mode = "off"
    capq.on = True; model(input_ids=ids[:, 1024:], past_key_values=kv.cache(None), use_cache=True); capq.on = False
    cos, sin = kv.cs
    for name, m in TESTS.items():
        rel, mx = [], []
        for li in range(kv.L):
            k = _ORIG_ROPE(kv.k[li], kv.k[li], cos, sin)[1].float()
            kq = kv.quant_k(kv.k[li], li, m)
            kq = _ORIG_ROPE(kq, kq, cos, sin)[1].float()
            q = Q[li][0]                                   # [16, 256, D]
            kk = k[0].repeat_interleave(q.shape[0] // kv.KH, 0); kkq = kq[0].repeat_interleave(q.shape[0] // kv.KH, 0)
            s = q @ kk.transpose(1, 2) / math.sqrt(kv.D); sq = q @ kkq.transpose(1, 2) / math.sqrt(kv.D)
            rel.append(((sq - s).pow(2).mean() / s.var()).sqrt().item())
            mx.append((sq - s).abs().max().item())
        out[name] = {"score error rms / score std (mean over layers)": round(float(np.mean(rel)), 4),
                     "max |score error| (max over layers)": round(float(np.max(mx)), 2)}
print(json.dumps(out, indent=1))
json.dump(out, open("results/key_scores.json", "w"), indent=1)
