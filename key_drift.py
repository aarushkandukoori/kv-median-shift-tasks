"""Why do pre-RoPE keys drift over the first tokens? A pilot on Qwen3-0.6B.

Question - the median pre-RoPE key of the first few tokens of a window differs from the median of later tokens
(the "key bias drifts over the starting tokens"). RoPE scores depend only on relative position, so the drift can
only come from how much context a token has. One candidate cause is the first token (the attention sink): a token
near the start may give the first token a different share of its attention than a token deep in the window, which
changes what flows into its residual stream and so its later-layer keys.

Test - two runs on the same WikiText-2 windows:
  normal    - the model as is (eager attention), recording each query's attention share on the first token
  sink held - every query after the first gives the first token exactly the share it gets, on average, from
              queries 256 to 511 (per layer and head, measured in the normal run); the rest is rescaled to sum to 1
If holding the share removes most of the drift, the sink share is the cause; if the drift stays, something else
about short contexts is.

Metric - per layer, the channel median of the pre-RoPE keys (output of k_norm, all KV heads flattened) over a band
of positions, pooled over windows, compared with the median over positions 256 to 511 of the same run: cosine and
relative distance |m_band - m_ref| / |m_ref|. A split-half control (256-383 vs 384-511) gives the noise floor.
Also: 2-bit per-channel key error (asymmetric, groups of 128 tokens, as in kvq.py) of the first group vs the others.

Usage: python3 key_drift.py [n_windows] [--smoke]   ->   results/key_drift.json, results/key_drift_curves.npz
"""
import sys, json, time
import numpy as np
import torch
import torch.nn.functional as F
import common
import transformers.models.qwen3.modeling_qwen3 as qm
from common import DEV, peak, empty
from data import test_windows
from kvq import qdq

SMOKE = "--smoke" in sys.argv
NW = 2 if SMOKE else int(next((a for a in sys.argv[1:] if a.isdigit()), 32))
T = 512
REF = (256, 512)
BANDS = [(0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256)]

STATE = {"mode": "normal", "target": None, "share": None}   # share[layer] sums attention on key 0 per query


def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """Eager attention (as in modeling_qwen3), with the first-token share recorded or held."""
    k = qm.repeat_kv(key, module.num_key_value_groups)
    v = qm.repeat_kv(value, module.num_key_value_groups)
    w = torch.matmul(query.float(), k.float().transpose(2, 3)) * scaling
    S = w.shape[-1]
    causal = torch.full((S, S), float("-inf"), device=w.device).triu(1)
    w = w + causal                                            # causal mask built here, whatever mask is passed
    w = F.softmax(w, dim=-1)                                  # [B, H, S, S], float32
    L = module.layer_idx
    if STATE["mode"] == "hold":
        tgt = STATE["target"][L].to(w.device)[None, :, None]  # [1, H, 1]
        s0 = w[..., 0]
        scale = (1 - tgt) / (1 - s0).clamp(min=1e-6)
        w = torch.cat([tgt.expand_as(s0)[..., None], w[..., 1:] * scale[..., None]], -1)
        w[:, :, 0, :] = 0
        w[:, :, 0, 0] = 1                                    # the first query can only see itself
    STATE["share"][L] += w[..., 0].sum(0).cpu()               # [H, S]
    out = torch.matmul(w.to(v.dtype), v).transpose(1, 2).contiguous()
    return out, None


qm.eager_attention_forward = attention


def collect(model, wins):
    """Pre-RoPE keys [layer] -> float16 tensor [windows, T, KH*D] on the CPU."""
    nl = model.config.num_hidden_layers
    keys = [torch.empty(len(wins), T, model.config.num_key_value_heads * model.config.head_dim, dtype=torch.float16)
            for _ in range(nl)]
    cur = {}
    hooks = [model.model.layers[L].self_attn.k_norm.register_forward_hook(
        lambda m, i, o, L=L: cur.__setitem__(L, o.reshape(o.shape[0], o.shape[1], -1)[0].float().cpu().half()))
        for L in range(nl)]
    H = model.config.num_attention_heads
    STATE["share"] = [torch.zeros(H, T) for _ in range(nl)]
    nll = []
    with torch.inference_mode():
        for i, w in enumerate(wins):
            x = torch.as_tensor(w)[None].to(DEV)
            nll.append(float(model(x, labels=x, use_cache=False).loss))
            for L in range(nl):
                keys[L][i] = cur[L]
            empty()
    for h in hooks:
        h.remove()
    share = torch.stack(STATE["share"]) / len(wins)            # [layers, H, T]
    STATE["ppl"] = float(np.exp(np.mean(nll)))
    return keys, share


def med(x):
    return x.float().median(0).values


def stats(keys):
    out = {"bands": {}, "split_half": {}}
    ref = [med(K[:, REF[0]:REF[1]].reshape(-1, K.shape[-1])) for K in keys]
    for a, b in BANDS:
        cs, ds = [], []
        for K, r in zip(keys, ref):
            m = med(K[:, a:b].reshape(-1, K.shape[-1]))
            cs.append(float(F.cosine_similarity(m, r, 0))); ds.append(float((m - r).norm() / r.norm()))
        out["bands"][f"{a}-{b}"] = {"cos_per_layer": cs, "dist_per_layer": ds, "tokens": (b - a) * keys[0].shape[0]}
    cs, ds = [], []
    for K in keys:
        m1 = med(K[:, 256:384].reshape(-1, K.shape[-1])); m2 = med(K[:, 384:512].reshape(-1, K.shape[-1]))
        cs.append(float(F.cosine_similarity(m1, m2, 0))); ds.append(float((m1 - m2).norm() / m2.norm()))
    out["split_half"] = {"cos_per_layer": cs, "dist_per_layer": ds}
    errs = []                                                 # 2-bit per-channel key error by 128-token group
    for K in keys:
        e = []
        for g in range(T // 128):
            x = K[:, g * 128:(g + 1) * 128].float()           # [windows, 128, F]
            q = qdq(x, 1)
            e.append(float(((q - x) ** 2).sum() / (x ** 2).sum()))
        errs.append(e)
    out["key_err_2bit_by_group"] = errs                        # [layer][group]
    return out


def check_matches_sdpa(tok, model, w):
    """This file's eager attention (normal mode) gives the same logits as the stock sdpa model."""
    STATE["mode"] = "normal"; STATE["share"] = [torch.zeros(model.config.num_attention_heads, len(w))
                                                 for _ in range(model.config.num_hidden_layers)]
    x = torch.as_tensor(w)[None].to(DEV)
    with torch.inference_mode():
        a = model(x, use_cache=False).logits.float()
        model.set_attn_implementation("sdpa")
        b = model(x, use_cache=False).logits.float()
        model.set_attn_implementation("eager")
        assert model.config._attn_implementation == "eager"
    return {"max_abs_logit_diff": float((a - b).abs().max()), "argmax_agree": float((a.argmax(-1) == b.argmax(-1)).float().mean())}


def main():
    t0 = time.time()
    tok, model = common.load(attn="eager")
    wins = test_windows(tok, NW, T)
    print(f"{len(wins)} windows x {T} tokens", flush=True)
    res, curves = {"windows": len(wins), "tokens_per_window": T, "ref_positions": list(REF)}, {}
    res["check_eager_vs_sdpa"] = check_matches_sdpa(tok, model, wins[0])
    print("check", res["check_eager_vs_sdpa"], flush=True)
    STATE["mode"] = "normal"
    keys, share = collect(model, wins)
    res["normal"] = stats(keys); res["normal"]["ppl"] = STATE["ppl"]
    curves["share_normal"] = share.numpy()
    print("normal done", peak(), f"{time.time() - t0:.0f}s", flush=True)
    target = share[:, :, REF[0]:REF[1]].mean(-1)              # [layers, H]
    curves["target"] = target.numpy()
    k0 = [K.clone() for K in keys[:1]]
    del keys
    STATE["mode"] = "hold"; STATE["target"] = target
    keys, share = collect(model, wins)
    res["sink_held"] = stats(keys); res["sink_held"]["ppl"] = STATE["ppl"]
    curves["share_held"] = share.numpy()
    res["check_layer0_keys_equal"] = bool(torch.equal(k0[0], keys[0]))
    res["check_held_share_max_abs_dev"] = float((share[:, :, 1:] - target[:, :, None]).abs().max())
    print("sink held done", peak(), f"{time.time() - t0:.0f}s", flush=True)
    name = "key_drift_smoke" if SMOKE else "key_drift"
    json.dump(res, open(f"results/{name}.json", "w"), indent=1)
    np.savez_compressed(f"results/{name}_curves.npz", **curves)
    print("wrote", name, peak(), flush=True)


if __name__ == "__main__":
    main()
