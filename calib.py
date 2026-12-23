"""Calibration on 32 WikiText-2 train windows of 1024 tokens.

  calib.py medians  - per layer, the median of pre-RoPE K and of V over each window, then the median over windows
                      ("medm" in the released generate_gha_bundle.py) -> results/medians.npz
  calib.py fit      - GHA (released gha.py, max_search_range from pick_max_search_range) on each layer's K and V
                      median, full width 1024 -> results/gha_fits.npz
"""
import sys, time
import numpy as np
from common import load, peak, empty, DEV
import torch
from kvq import KV
from data import calib_windows
from gha import gha, _build_sylvester_hadamard, pick_max_search_range

step = sys.argv[1]
if step == "medians":
    tok, model = load()
    kv = KV(model)
    wins = calib_windows(tok)
    K, V = [], []
    t = time.time()
    with torch.inference_mode():
        for w in wins:
            kv.mode = "raw"
            model(input_ids=torch.as_tensor(w)[None].to(DEV), use_cache=False, logits_to_keep=1)
            kv.mode = "off"
            K.append(torch.stack([kv.k[l][0].transpose(0, 1).reshape(len(w), -1).float().median(0).values
                                  for l in range(kv.L)]).cpu())
            V.append(torch.stack([kv.v[l][0].float().median(0).values for l in range(kv.L)]).cpu())
            empty()
    k = torch.stack(K).median(0).values.numpy()
    v = torch.stack(V).median(0).values.numpy()
    np.savez("results/medians.npz", k=k, v=v, tokens=np.array(sum(len(w) for w in wins)))
    print(f"medians: {len(wins)} windows, {sum(len(w) for w in wins)} tokens, {time.time() - t:.0f}s, {peak()}")

elif step == "fit":
    M = np.load("results/medians.npz")
    F = M["k"].shape[1]
    H = _build_sylvester_hadamard(F, "cpu", torch.float32)
    out = {}
    t = time.time()
    for site in ("k", "v"):
        P, S = [], []
        for l in range(len(M[site])):
            p, s = gha(torch.as_tensor(M[site][l]).float(), h=H, max_search_range=pick_max_search_range(F))
            P.append(p.numpy()); S.append(s.numpy())
        out[f"{site}_perm"], out[f"{site}_signs"] = np.stack(P), np.stack(S)
        print(f"fitted {site}: {time.time() - t:.0f}s", flush=True)
    np.savez("results/gha_fits.npz", **out)
