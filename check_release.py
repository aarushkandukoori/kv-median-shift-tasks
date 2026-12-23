"""Perplexity on the first two test windows through the released kv_quant.py (independent prefill), to compare with
this repo. Usage: check_release.py <path to the released GHA repo> -> results/check_release.json"""
import sys, json, math
REL = sys.argv[1]
sys.path.insert(0, REL)
import kv_quant, kv_bundle
sys.path.insert(1, ".")
from common import load, DEV
import numpy as np, torch
import torch.nn.functional as Fn
from transformers.cache_utils import DynamicCache
from data import test_windows

tok, model = load()
wins = test_windows(tok, 2, 1280)
out = {}
for name, bundle in (("direct", None), ("rht seed 0", kv_bundle.KVBundle(kv_bundle.make_random_bundle(128, 0, 28, 8)))):
    h = kv_quant.install_pre_rope_kv_quant(model, bits=2, block_size=128, bundle=bundle, out_mode="none",
                                           k_mode="per_channel", hadamard_block=None, defer=True)
    for w in wins:
        ids = torch.as_tensor(w)[None].to(DEV)
        with torch.inference_mode():
            past = DynamicCache()
            pref = model(input_ids=ids[:, :1024], past_key_values=past, use_cache=True, logits_to_keep=1)
            h.apply_deferred(pref.past_key_values)
            lo = model(input_ids=ids[:, 1024:], past_key_values=pref.past_key_values, use_cache=True).logits[0, :-1].float()
        out.setdefault(f"released code, {name}", []).append(math.exp(Fn.cross_entropy(lo, ids[0, 1025:]).item()))
        h._pending_k.clear(); h._pending_v.clear()
    h.remove()
print(json.dumps(out, indent=1))
json.dump(out, open("results/check_release.json", "w"), indent=1)
