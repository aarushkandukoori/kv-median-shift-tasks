"""WikiText-2 test perplexity with a quantized prompt cache.

Each window has 1024 context tokens and 256 more. The context runs unquantized, its cache is quantized (independent
prefill), and the next 255 tokens are scored with the context cache quantized and their own cache in bf16.
Usage: ppl.py [n_windows] [--smoke] [--first]   -> results/ppl.json (--first: only the "first token exact" runs,
-> results/ppl_first.json)
"""
import sys, json, time, math
import numpy as np
from common import load, peak, empty, DEV
import torch
import torch.nn.functional as Fn
from kvq import KV, methods
from data import test_windows

CTX, CONT = 1024, 256
smoke = "--smoke" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
N = int(args[0]) if args else 128

tok, model = load()
kv = KV(model)
fits, med = np.load("results/gha_fits.npz"), np.load("results/medians.npz")
first = "--first" in sys.argv
if first:
    METHODS = [m for m in methods(kv.L, kv.F, fits, med, rht_seeds=(0, 1, 2), device=DEV, first=True) if m.first_exact]
else:
    METHODS = [None] + methods(kv.L, kv.F, fits, med, rht_seeds=(0, 1, 2), device=DEV, kv_both=True)
wins = test_windows(tok, N, CTX + CONT)
res = {("bf16" if m is None else m.name): [] for m in METHODS}
t = time.time()
with torch.inference_mode():
    for i, w in enumerate(wins):
        ids = torch.as_tensor(w)[None].to(DEV)
        kv.mode = "raw"
        model(input_ids=ids[:, :CTX], use_cache=False, logits_to_keep=1)
        kv.mode = "off"
        tgt = ids[0, CTX + 1:]
        for m in METHODS:
            out = model(input_ids=ids[:, CTX:], past_key_values=kv.cache(m), use_cache=True)
            nll = Fn.cross_entropy(out.logits[0, :-1].float(), tgt, reduction="sum").item()
            res["bf16" if m is None else m.name].append(nll)
            del out
        empty()
        if i == 0 or (i + 1) % 8 == 0:
            print(f"window {i + 1}/{len(wins)} {time.time() - t:.0f}s {peak()}", flush=True)
ntok = len(wins) * (CONT - 1)
summary = {k: round(math.exp(sum(v) / ntok), 4) for k, v in res.items()}
print(summary)
json.dump({"windows": len(wins), "scored_tokens": ntok, "ctx": CTX, "cont": CONT, "nll_per_window": res,
           "ppl": summary}, open(f"results/ppl{'_first' if first else ''}{'_smoke' if smoke else ''}.json", "w"), indent=1)
