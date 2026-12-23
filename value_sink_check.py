"""Why the value median shift can hurt: the first token. On the first 4 test windows (1024-token context):
its value norm next to a typical token, the attention it gets from the next 256 queries, and its value error.
-> results/value_sink_check.json"""
import json, math
import numpy as np
from common import load, DEV
import torch
import transformers.models.qwen3.modeling_qwen3 as qm
from kvq import KV, methods, _ORIG_ROPE
from data import test_windows

tok, model = load()
kv = KV(model)
fits, med = np.load("results/gha_fits.npz"), np.load("results/medians.npz")
M = {m.name: m for m in methods(kv.L, kv.F, fits, med, rht_seeds=(0,), device=DEV)}
Q = {}
wrapped = qm.apply_rotary_pos_emb
def capq(q, k, cos, sin, *a, **kw):
    r = wrapped(q, k, cos, sin, *a, **kw)
    if capq.on:
        Q[kv.cur] = r[0].detach().float()
    return r
capq.on = False
qm.apply_rotary_pos_emb = capq
acc = {}
with torch.inference_mode():
    for w in test_windows(tok, 4, 1280):
        ids = torch.as_tensor(w)[None].to(DEV)
        kv.mode = "raw"; model(input_ids=ids[:, :1024], use_cache=False, logits_to_keep=1); kv.mode = "off"
        capq.on = True; model(input_ids=ids[:, 1024:], past_key_values=kv.cache(None), use_cache=True); capq.on = False
        cos, sin = kv.cs
        for li in range(kv.L):
            v = kv.v[li][0].float()
            n = v.norm(dim=1)
            acc.setdefault("first token value norm / median token value norm", []).append((n[0] / n[1:].median()).item())
            k = _ORIG_ROPE(kv.k[li], kv.k[li], cos, sin)[1][0].float()
            q = Q[li][0]
            kk = k.repeat_interleave(q.shape[0] // kv.KH, 0)
            p = torch.softmax(q @ kk.transpose(1, 2) / math.sqrt(kv.D), -1)        # over the 1024 context tokens
            acc.setdefault("attention on the first token (share of context attention)", []).append(p[..., 0].mean().item())
            for name in ("direct", "shift + direct", "gha", "shift + gha"):
                vq = kv.quant_v(kv.v[li], li, M[name])[0].transpose(0, 1).reshape(len(v), -1).float()
                e = (vq - v).norm(dim=1)
                acc.setdefault(f"{name}: first token value error / median token value norm", []).append((e[0] / n[1:].median()).item())
                acc.setdefault(f"{name}: other tokens, mean value error / median token value norm", []).append((e[1:].mean() / n[1:].median()).item())
out = {k: round(float(np.mean(v)), 4) for k, v in acc.items()}
print(json.dumps(out, indent=1))
json.dump(out, open("results/value_sink_check.json", "w"), indent=1)
