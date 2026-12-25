"""Where does the shared pre-RoPE key bias come from? A first split into parts, on Qwen3-0.6B.

Bias = the channel median of the pre-RoPE keys (output of k_norm, all KV heads flattened) over a set of tokens.
Bias share = |median|^2 / mean |k|^2 over the same tokens (1 = every key is the same vector, 0 = no shared part).
Drift of a band of positions = |median of the band - reference median| / |reference median|, where the reference is
positions 256 to 511 of plain WikiText windows. Means over layers 1 to 27 (layer 0 keys come from the token alone).

Parts tested
  first   - the network with no context: each of the 2048 most frequent WikiText test tokens run alone (a token at
            position 0 only sees itself, so its key does not depend on anything before it). Is there a bias already,
            and how far along the line from the reference median to this one does each band of a real window sit?
  prefix  - P = 1, 4, 16, 64 tokens put before each 512-token window: <|endoftext|> repeated, "\\n" repeated, or the
            real text that came before. If the drift follows how many tokens came before, window position j with a
            prefix of P looks like position P + j of a plain window.
  gamma   - the learned scale of k_norm divided out (the keys before that scale): bias share and drift.
  rope    - share of the bias, and of the drift, that sits in the low-frequency rotary pairs (period longer than
            the 40960-token context, the bands Jonasson 2025 and Chen et al. 2026 point to).
  random  - the same architecture with random weights (transformers' default init, seed 0): what the architecture
            alone gives, before training.
  writes  - the mean key before k_norm is linear in the residual stream, so it splits exactly into what the token
            embedding, each attention output and each MLP output wrote (direct path only).

Usage: python3 bias_split.py [n_windows] [--smoke]  ->  results/bias_split.json
"""
import sys, json, time, math
import numpy as np
import torch
import torch.nn.functional as F
import common
from common import DEV, peak, empty
from data import wiki_ids

SMOKE = "--smoke" in sys.argv
NW = 2 if SMOKE else int(next((a for a in sys.argv[1:] if a.isdigit()), 32))
T, PRE = 512, 64
REF = (256, 512)
BANDS = [(0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256)]
PREFIXES = [1, 4, 16, 64]
NFIRST = 256 if SMOKE else 2048
NWRITE = 2 if SMOKE else 8


def windows(tok):
    ids = wiki_ids(tok, "test")
    L = T + PRE
    return [np.array(ids[i * L:(i + 1) * L]) for i in range(min(NW, len(ids) // L))], ids


def keys_of(model, seqs, keep, pre_gamma=False):
    """Pre-RoPE keys of the last `keep` positions: list over layers of float16 [n, keep, KH*D] on the CPU.
    pre_gamma: the k_norm output before its learned scale (each head's key divided by its RMS)."""
    nl = model.config.num_hidden_layers
    eps = model.config.rms_norm_eps
    cur = {}

    def grab(L, o):
        cur[L] = o.reshape(o.shape[0], o.shape[1], -1)[:, -keep:].float().cpu().half()

    def hook(m, i, o, L):
        if pre_gamma:
            x = i[0].float()
            grab(L, x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))
        else:
            grab(L, o)
    hooks = [model.model.layers[L].self_attn.k_norm.register_forward_hook(
        lambda m, i, o, L=L: hook(m, i, o, L)) for L in range(nl)]
    out = [[] for _ in range(nl)]
    with torch.inference_mode():
        for s in seqs:
            model(torch.as_tensor(np.atleast_2d(s)).to(DEV), use_cache=False)
            for L in range(nl):
                out[L].append(cur[L])
            empty()
    for h in hooks:
        h.remove()
    return [torch.cat(o) for o in out]


def med(x):
    return x.reshape(-1, x.shape[-1]).float().median(0).values


def share(x):
    x = x.reshape(-1, x.shape[-1]).float()
    return float(med(x).pow(2).sum() / x.pow(2).sum(-1).mean())


def dist(m, r):
    return float((m - r).norm() / r.norm())


def cos(a, b):
    return float(F.cosine_similarity(a, b, 0))


def band_meds(K, offset=0):
    """Medians per band (positions counted from `offset`) and of the reference band, per layer."""
    return {f"{a}-{b}": [med(k[:, offset + a:offset + b]) for k in K] for a, b in BANDS}


def mean_l(v):
    return round(float(np.mean(v[1:])), 4)


def curve(meds, ref):
    return {k: {"dist": mean_l([dist(m, r) for m, r in zip(v, ref)]), "cos": mean_l([cos(m, r) for m, r in zip(v, ref)])}
            for k, v in meds.items()}


def low_freq_mask(cfg):
    """Channels (all KV heads flattened) of rotary pairs whose period is longer than the context length."""
    D = cfg.head_dim
    base = (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta") or getattr(cfg, "rope_theta")
    i = np.arange(D // 2)
    theta = base ** (-2 * i / D)
    low = 2 * math.pi / theta > cfg.max_position_embeddings
    m = np.concatenate([low, low])                              # rotate_half layout: pair (i, i + D/2)
    return torch.as_tensor(np.tile(m, cfg.num_key_value_heads)), int(low.sum()), D // 2


def frac_in(v, mask):
    return float(v[mask].pow(2).sum() / v.pow(2).sum())


def null_by_band(K, draws=5):
    """Drift a band of the same size gets from sampling alone: `width` random positions from 256-383 against the
    median of 384-511, mean of `draws` draws (no position effect inside the late part)."""
    g = torch.Generator().manual_seed(0)
    out = {}
    for a, b in BANDS:
        w = min(b - a, 128)
        ds = []
        for _ in range(draws):
            idx = 256 + torch.randperm(128, generator=g)[:w]
            ds.append(mean_l([dist(med(k[:, idx]), med(k[:, 384:512])) for k in K]))
        out[f"{a}-{b}"] = round(float(np.mean(ds)), 4)
    return out


def analyse_plain(K, cfg, gam=None):
    """Bias share, drift curve, low-frequency shares for plain windows (keys K of the last T positions)."""
    ref = [med(k[:, REF[0]:REF[1]]) for k in K]
    meds = band_meds(K)
    mask, nlow, npair = low_freq_mask(cfg)
    early = [med(k[:, 1:16]) for k in K]
    r = {"bias_share_late": mean_l([share(k[:, REF[0]:REF[1]]) for k in K]),
         "bias_share_by_band": {kk: mean_l([share(k[:, a:b]) for k in K]) for (a, b), kk in
                                zip(BANDS, meds) if b - a >= 4},
         "drift": curve(meds, ref),
         "split_half_noise": mean_l([dist(med(k[:, 256:384]), med(k[:, 384:512])) for k in K]),
         "null_by_band": null_by_band(K),
         "low_freq_pairs": f"{nlow} of {npair}",
         "low_freq_share_of_channels": round(nlow / npair, 4),
         "low_freq_share_of_key_energy": mean_l([frac_in(k[:, REF[0]:REF[1]].reshape(-1, k.shape[-1]).float().pow(2).mean(0).sqrt(), mask) for k in K]),
         "low_freq_share_of_bias": mean_l([frac_in(m, mask) for m in ref]),
         "low_freq_share_of_drift_1_16": mean_l([frac_in(e - m, mask) for e, m in zip(early, ref)])}
    return r, ref, meds


def first_token_part(model, tok, ids, ref, cfg):
    """Each frequent token run alone (position 0). Bias at the first token and where real bands sit between."""
    counts = np.bincount(np.asarray(ids), minlength=cfg.vocab_size)
    top = np.argsort(-counts)[:NFIRST]
    K0 = keys_of(model, [top[i:i + 256].reshape(-1, 1) for i in range(0, len(top), 256)], 1)
    m0 = [med(k) for k in K0]
    return K0, m0, {"tokens": int(len(top)),
                    "bias_share_first": mean_l([share(k) for k in K0]),
                    "cos_first_vs_ref": mean_l([cos(a, b) for a, b in zip(m0, ref)]),
                    "dist_first_vs_ref": mean_l([dist(a, b) for a, b in zip(m0, ref)])}


def along_line(meds, m0, ref):
    """t = how far each band median sits from the reference toward the first-token median (1 = at it, 0 = at ref);
    on_line = share of the band's drift vector that lies on that line."""
    out = {}
    for k, v in meds.items():
        ts, fs = [], []
        for m, a, r in zip(v, m0, ref):
            d, u = m - r, a - r
            t = float(d @ u / (u @ u)); ts.append(t)
            fs.append(float((t * u).pow(2).sum() / d.pow(2).sum().clamp(min=1e-12)))
        out[k] = {"t": mean_l(ts), "on_line": mean_l(fs)}
    return out


def writes(model, seqs, ref, gam):
    """Exact split of the mean pre-k_norm key (Wk times the normed residual) into what each part wrote."""
    cfg = model.config
    nl, H = cfg.num_hidden_layers, cfg.hidden_size
    comp = {}
    hooks = [model.model.embed_tokens.register_forward_hook(lambda m, i, o: comp.__setitem__(0, o[0].float()))]
    for l, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.register_forward_hook(lambda m, i, o, l=l: comp.__setitem__(1 + 2 * l, o[0][0].float())))
        hooks.append(layer.mlp.register_forward_hook(lambda m, i, o, l=l: comp.__setitem__(2 + 2 * l, o[0].float())))
    bands = {"late": (REF[0], REF[1]), "early": (1, 16)}
    acc = {b: torch.zeros(nl, 2 * nl + 1, H, device=DEV) for b in bands}
    worst = 0.0
    with torch.inference_mode():
        for s in seqs:
            out = model(torch.as_tensor(s)[None].to(DEV), use_cache=False, output_hidden_states=True)
            C = torch.stack([comp[i] for i in range(2 * nl + 1)])          # [parts, T, H]
            for L in range(nl):
                h = out.hidden_states[L][0].float()
                rec = C[:2 * L + 1].sum(0)
                worst = max(worst, float((rec - h).norm() / h.norm()))
                w = 1.0 / h.pow(2).mean(-1).add(cfg.rms_norm_eps).sqrt()   # [T]
                for b, (a, z) in bands.items():
                    acc[b][L, :2 * L + 1] += (C[:2 * L + 1, a:z] * w[None, a:z, None]).mean(1)
            empty()
    for h in hooks:
        h.remove()
    res = {"windows": len(seqs), "residual_rebuild_max_rel_err": worst}
    tab = {}
    for L in range(1, nl):
        att = model.model.layers[L].self_attn
        g = model.model.layers[L].input_layernorm.weight.float()
        Wk = att.k_proj.weight.float()
        late = (acc["late"][L] / len(seqs)) * g @ Wk.T                    # [parts, KH*D]
        early = (acc["early"][L] / len(seqs)) * g @ Wk.T
        row = {"cos_mean_prenorm_times_gamma_vs_median": cos((late.sum(0) * gam[L].to(DEV)).cpu(), ref[L])}
        for name, P in (("bias", late), ("drift", early - late)):
            tot = P.sum(0)
            f = (P @ tot) / (tot @ tot)                                   # share of the total along it, sums to 1
            row[name] = {"embedding": float(f[0]), "attention": float(f[1::2].sum()), "mlp": float(f[2::2].sum()),
                         "top_part": ["embedding" if i == 0 else f"{'attn' if i % 2 else 'mlp'}{(i - 1) // 2}"
                                      for i in [int(f.argmax())]][0], "top_share": float(f.max())}
        tab[L] = row
    for name in ("bias", "drift"):
        res[name] = {p: round(float(np.mean([tab[L][name][p] for L in tab])), 4) for p in ("embedding", "attention", "mlp")}
        tops = {}
        for L in tab:
            tops[tab[L][name]["top_part"]] = tops.get(tab[L][name]["top_part"], 0) + 1
        res[name]["most_common_top_part"] = max(tops, key=tops.get)
        res[name]["layers_with_that_top_part"] = tops[res[name]["most_common_top_part"]]
    res["cos_mean_prenorm_times_gamma_vs_median"] = round(float(np.mean([tab[L]["cos_mean_prenorm_times_gamma_vs_median"] for L in tab])), 4)
    res["per_layer"] = tab
    return res


def main():
    t0 = time.time()
    tok, model = common.load()
    cfg = model.config
    wins, ids = windows(tok)
    print(f"{len(wins)} windows x {T} (+{PRE} prefix room)", flush=True)
    R = {"model": "Qwen/Qwen3-0.6B", "dtype": "bfloat16", "windows": len(wins), "tokens_per_window": T,
         "ref_positions": list(REF), "layers_averaged": "1-27"}

    # plain windows
    K = keys_of(model, [w[PRE:] for w in wins], T)
    R["plain"], ref, meds = analyse_plain(K, cfg)
    print("plain", R["plain"]["bias_share_late"], peak(), f"{time.time() - t0:.0f}s", flush=True)

    # count-matched curve: positions P + band of plain windows, for each prefix length
    R["plain_shifted"] = {P: curve({f"{a}-{b}": [med(k[:, P + a:P + b]) for k in K] for a, b in BANDS
                                    if P + b <= REF[0]}, ref) for P in PREFIXES}

    # first token alone
    K0, m0, R["first"] = first_token_part(model, tok, ids, ref, cfg)
    R["first"]["along_line"] = along_line(meds, m0, ref)
    same = keys_of(model, [np.array([[wins[0][PRE]]])], 1)
    R["first"]["check_pos0_equals_alone_max_rel_diff"] = max(
        float((same[L][0, 0].float() - K[L][0, 0].float()).norm() / K[L][0, 0].float().norm())
        for L in range(cfg.num_hidden_layers))
    del K0
    print("first", R["first"]["bias_share_first"], R["first"]["cos_first_vs_ref"], peak(), flush=True)

    # gamma of k_norm divided out (in place: K is not needed after this)
    gam = [model.model.layers[L].self_attn.k_norm.weight.detach().float().cpu().repeat(cfg.num_key_value_heads)
           for L in range(cfg.num_hidden_layers)]
    R["gamma_stats"] = {"min_abs": round(min(float(g.abs().min()) for g in gam), 6),
                        "max_abs": round(max(float(g.abs().max()) for g in gam), 4),
                        "median_abs": round(float(torch.cat(gam).abs().median()), 4),
                        "low_freq_mean_abs": round(float(torch.cat([g[low_freq_mask(cfg)[0]] for g in gam]).abs().mean()), 4),
                        "other_mean_abs": round(float(torch.cat([g[~low_freq_mask(cfg)[0]] for g in gam]).abs().mean()), 4)}
    top = []
    for g, r in zip(gam, ref):                                   # bias energy in the top 10% |gamma| channels
        idx = g.abs().argsort(descending=True)[:len(g) // 10]
        top.append(float(r[idx].pow(2).sum() / r.pow(2).sum()))
    R["gamma_stats"]["bias_share_in_top10pct_gamma_channels"] = mean_l(top)

    # mean-key writes
    R["writes"] = writes(model, [w[PRE:] for w in wins[:NWRITE]], ref, gam)
    print("writes", R["writes"]["bias"], R["writes"]["drift"], peak(), flush=True)

    del K
    empty()
    U = keys_of(model, [w[PRE:] for w in wins], T, pre_gamma=True)
    R["no_gamma"], _, _ = analyse_plain(U, cfg)
    del U
    empty()

    # prefixes
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    nl_id = tok("\n")["input_ids"][0]
    R["prefix_tokens"] = {"endoftext": int(eot), "newline": int(nl_id)}
    R["prefix"] = {}
    for kind in ("endoftext", "newline", "text"):
        R["prefix"][kind] = {}
        for P in PREFIXES:
            seqs = []
            for w in wins:
                pre = w[PRE - P:PRE] if kind == "text" else np.full(P, eot if kind == "endoftext" else nl_id)
                seqs.append(np.concatenate([pre, w[PRE:]]))
            Kp = keys_of(model, seqs, T)
            R["prefix"][kind][P] = curve(band_meds(Kp), ref)
            del Kp
            empty()
        print("prefix", kind, peak(), f"{time.time() - t0:.0f}s", flush=True)

    # random weights, same architecture
    del model
    empty()
    from transformers import AutoModelForCausalLM
    torch.manual_seed(0)
    rnd = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16).to(DEV).eval()
    Kr = keys_of(rnd, [w[PRE:] for w in wins], T)
    R["random_init"], ref_r, meds_r = analyse_plain(Kr, cfg)
    K0r, m0r, R["random_init"]["first"] = first_token_part(rnd, tok, ids, ref_r, cfg)
    R["random_init"]["first"]["along_line"] = along_line(meds_r, m0r, ref_r)
    print("random", R["random_init"]["bias_share_late"], peak(), f"{time.time() - t0:.0f}s", flush=True)
    R["peak"] = peak()
    R["seconds"] = round(time.time() - t0)
    name = "bias_split_smoke" if SMOKE else "bias_split"
    json.dump(R, open(f"results/{name}.json", "w"), indent=1)
    print("wrote", name, peak(), flush=True)


if __name__ == "__main__":
    main()
