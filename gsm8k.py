"""GSM8K, first N test questions, 5-shot chain of thought with the quantized prompt cache (as in the released
eval_gsm8k.py with --kv-quant pre_rope --pre-rope-prefill independent): one unquantized prefill, the first token
from it, then the cache is quantized and up to 255 more tokens are generated greedily with unquantized decode KV.
Usage: gsm8k.py N [--smoke]   -> results/gsm8k.jsonl (one line per question and method; reruns skip finished lines)
"""
import sys, json, os, time
import numpy as np
from common import load, peak, empty, DEV
import torch
from kvq import KV, methods
from data import gsm8k, gold, pred, gsm8k_prompt

MAX_NEW = 256
args = [a for a in sys.argv[1:] if not a.startswith("--")]
N = int(args[0])
smoke = "--smoke" in sys.argv
OUT = f"results/gsm8k{'_smoke' if smoke else ''}.jsonl"
KEEP = ["direct", "shift + direct", "rht seed 0", "shift + rht seed 0", "gha", "shift + gha",
        "gha, first token exact", "shift + gha, first token exact"]

tok, model = load()
kv = KV(model)
fits, med = np.load("results/gha_fits.npz"), np.load("results/medians.npz")
METHODS = [None] + [m for m in methods(kv.L, kv.F, fits, med, rht_seeds=(0,), device=DEV, first=True)
                   if m.name in KEEP]
train = gsm8k("train")[:5]
shots = [(r["question"], r["answer"]) for r in train]
rows = gsm8k("test")[:N]
done = set()
if os.path.exists(OUT):
    done = {(r["i"], r["method"]) for r in map(json.loads, open(OUT))}
f = open(OUT, "a")
t = time.time()
for i, row in enumerate(rows):
    names = ["bf16" if m is None else m.name for m in METHODS]
    if all((i, n) in done for n in names):
        continue
    ids = gsm8k_prompt(tok, row["question"], shots).to(DEV)
    with torch.inference_mode():
        kv.mode = "raw"
        pref = model(input_ids=ids, use_cache=False, logits_to_keep=1)
        kv.mode = "off"
        first = pref.logits[:, -1].argmax(-1, keepdim=True)
        del pref
        for m, name in zip(METHODS, names):
            if (i, name) in done:
                continue
            out = model.generate(input_ids=first, past_key_values=kv.cache(m),
                                 attention_mask=torch.ones(1, ids.shape[1] + 1, dtype=torch.long, device=DEV),
                                 max_new_tokens=MAX_NEW - 1, do_sample=False, pad_token_id=tok.eos_token_id)
            text = tok.decode(torch.cat([first[0], out[0, 1:]]), skip_special_tokens=True)
            p, g = pred(text), gold(row["answer"])
            f.write(json.dumps({"i": i, "method": name, "gold": g, "pred": p, "score": int(p != "" and p == g),
                                "new_tokens": int(out.shape[1]), "prompt_tokens": int(ids.shape[1]),
                                "gen": text[:2000]}) + "\n")
            f.flush()
            empty()
    gpu = torch.mps.driver_allocated_memory() / 1e9 if DEV == "mps" else 0.0
    print(f"question {i + 1}/{N} {time.time() - t:.0f}s {peak()}, GPU driver memory {gpu:.2f} GB", flush=True)
