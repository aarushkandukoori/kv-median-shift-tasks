"""Keys: per-layer (PL) vs per-head (PH) Hadamard, perplexity on the first two test windows, and per-head key error.
-> results/key_ph_check.json"""
import json, math
import numpy as np
from common import load, DEV
import torch
import torch.nn.functional as Fn
from kvq import KV, Method, methods
from data import test_windows

tok, model = load()
kv = KV(model)
fits, med = np.load("results/gha_fits.npz"), np.load("results/medians.npz")
M = {m.name: m for m in methods(kv.L, kv.F, fits, med, rht_seeds=(0,), device=DEV, kv_both=True)}
r = M["K+V rht seed 0"]
g = torch.Generator(); g.manual_seed(0)
s128 = (torch.randint(0, 2, (kv.D,), generator=g, dtype=torch.int64) * 2 - 1).float().to(DEV)
ph = [(torch.arange(kv.F, device=DEV), s128.repeat(kv.KH))] * kv.L
TESTS = {"direct": M["direct"], "rht PL both": r,
         "rht PH keys, PL values": Method("x", ph, r.v_tf, k_block=128),
         "rht PH both": Method("x", ph, ph, k_block=128, v_block=128)}
out = {}
with torch.inference_mode():
    for wi, w in enumerate(test_windows(tok, 2, 1280)):
        ids = torch.as_tensor(w)[None].to(DEV)
        kv.mode = "raw"; model(input_ids=ids[:, :1024], use_cache=False, logits_to_keep=1); kv.mode = "off"
        if wi == 0:
            hn = torch.stack([kv.k[l][0].float().pow(2).sum((1, 2)).sqrt() for l in range(kv.L)])   # [L, KH]
            out["key norm ratio, largest head / smallest head (median over layers)"] = round(float((hn.max(1).values / hn.min(1).values).median()), 2)
            for name in ("direct", "rht PL both", "rht PH both"):
                e = []
                for li in range(kv.L):
                    k = kv.k[li][0].float(); kq = kv.quant_k(kv.k[li], li, TESTS[name])[0].float()
                    e.append(((kq - k).pow(2).sum((1, 2)) / k.pow(2).sum((1, 2))).cpu().numpy())
                e = np.stack(e)
                out[f"{name}: per-head key rel err, median / max over (layer, head)"] = [round(float(np.median(e)), 4), round(float(e.max()), 4)]
        for name, m in TESTS.items():
            lo = model(input_ids=ids[:, 1024:], past_key_values=kv.cache(m), use_cache=True).logits[0, :-1].float()
            out.setdefault(f"ppl {name}", []).append(round(math.exp(Fn.cross_entropy(lo, ids[0, 1025:]).item()), 3))
print(json.dumps(out, indent=1))
json.dump(out, open("results/key_ph_check.json", "w"), indent=1)
