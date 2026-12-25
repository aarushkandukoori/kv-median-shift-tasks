"""Does the shared pre-RoPE key bias also appear with gated attention? Qwen3.5-0.8B, 4-bit MLX weights.

Qwen3.5-0.8B has a sigmoid output gate on its 6 softmax-attention layers (layers 3, 7, ..., 23; the other 18 are
Gated DeltaNet linear-attention layers). Only the first 64 of each head's 256 channels are rotated. It differs from
Qwen3-0.6B in many ways (hybrid layers, partial RoPE, training, 4-bit weights), so this is a first look, not a
controlled gate / no-gate comparison.

Same measures as bias_split.py, on the 6 softmax-attention layers: bias share, drift by band, the first token run
alone, where the bias sits (low-frequency rotary pairs, rotated vs unrotated channels), and the attention share on
the first token by query band, computed from the post-RoPE queries and keys of this run.

Usage: python3 gated_bias.py [n_windows] [--smoke]  ->  results/gated_bias.json
"""
import sys, json, time, glob, os, math, resource
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models import qwen3_next

SMOKE = "--smoke" in sys.argv
NW = 2 if SMOKE else int(next((a for a in sys.argv[1:] if a.isdigit()), 32))
T = 512
REF = (256, 512)
BANDS = [(0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256)]
NFIRST = 256 if SMOKE else 2048
HUB = os.path.expanduser("~/.cache/huggingface/hub")
mx.set_cache_limit(256 * 1024 * 1024)

CAP = {"on": False, "k": {}, "share": {}}


class Recorder(nn.Module):
    """Wraps an attention layer: records pre-RoPE keys and the attention share on key 0, then runs it as is."""

    def __init__(self, att, idx):
        super().__init__()
        self.att, self.idx = att, idx

    def __call__(self, x, mask=None, cache=None):
        a = self.att
        B, L, _ = x.shape
        q, _g = mx.split(a.q_proj(x).reshape(B, L, a.num_attention_heads, -1), 2, axis=-1)
        k = a.k_norm(a.k_proj(x).reshape(B, L, a.num_key_value_heads, -1))
        CAP["k"].setdefault(self.idx, []).append(np.array(k.reshape(B, L, -1).astype(mx.float32)).astype(np.float16))
        if CAP["on"] and L > 1:
            qr = a.rope(a.q_norm(q).transpose(0, 2, 1, 3)).astype(mx.float32)
            kr = a.rope(k.transpose(0, 2, 1, 3)).astype(mx.float32)
            kr = mx.repeat(kr, a.num_attention_heads // a.num_key_value_heads, axis=1)
            s = (qr @ kr.transpose(0, 1, 3, 2)) * a.scale
            s = s + mx.triu(mx.full((L, L), -mx.inf), k=1)
            w = mx.softmax(s, axis=-1)[..., 0]                     # [B, H, L]
            CAP["share"].setdefault(self.idx, []).append(np.array(w.mean(axis=(0, 1))))
        return a(x, mask, cache)


def med(x):
    return np.median(x.reshape(-1, x.shape[-1]).astype(np.float32), axis=0)


def share(x):
    x = x.reshape(-1, x.shape[-1]).astype(np.float32)
    return float((med(x) ** 2).sum() / (x ** 2).sum(-1).mean())


def dist(m, r):
    return float(np.linalg.norm(m - r) / np.linalg.norm(r))


def cos(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def frac_in(v, mask):
    return float((v[mask] ** 2).sum() / (v ** 2).sum())


def main():
    t0 = time.time()
    path = sorted(glob.glob(f"{HUB}/models--mlx-community--Qwen3.5-0.8B-4bit/snapshots/*"))[0]
    model, tok = load(path)
    lm = model.language_model.model if hasattr(model, "language_model") else model.model
    full = [i for i, l in enumerate(lm.layers) if not l.is_linear]
    for i in full:
        lm.layers[i].self_attn = Recorder(lm.layers[i].self_attn, i)
    att0 = lm.layers[full[0]].self_attn.att
    D, KH = att0.head_dim, att0.num_key_value_heads
    rot = int(D * 0.25)
    cfg = json.load(open(f"{path}/config.json"))["text_config"]
    base, pmax = cfg["rope_parameters"]["rope_theta"], cfg["max_position_embeddings"]
    i = np.arange(rot // 2)
    low = 2 * math.pi / (base ** (-2 * i / rot)) > pmax
    head_low = np.zeros(D, bool); head_low[:rot // 2] = low; head_low[rot // 2:rot] = low
    head_rot = np.zeros(D, bool); head_rot[:rot] = True
    mask_low, mask_rot = np.tile(head_low, KH), np.tile(head_rot, KH)

    import pyarrow.parquet as pq
    f = sorted(glob.glob(f"{HUB}/datasets--Salesforce--wikitext/snapshots/*"))[0] + "/wikitext-2-raw-v1/test-00000-of-00001.parquet"
    text = pq.read_table(f)["text"].to_pylist()
    ids = []
    for j in range(0, len(text), 2000):
        ids.extend(tok.encode("\n\n".join(text[j:j + 2000]) + "\n\n"))
    PRE = 64
    wins = [np.array(ids[j * (T + PRE) + PRE:(j + 1) * (T + PRE)]) for j in range(NW)]   # same text spans as bias_split.py

    CAP["on"] = True
    nll = []
    for w in wins:
        x = mx.array(w[None])
        logits = model(x).astype(mx.float32)
        lp = logits[0, :-1] - mx.logsumexp(logits[0, :-1], axis=-1, keepdims=True)
        nll.append(float(-mx.take_along_axis(lp, mx.array(w[1:, None]), axis=-1).mean()))
        mx.clear_cache()
    CAP["on"] = False
    K = {L: np.concatenate(CAP["k"][L]) for L in full}               # [NW, T, KH*D]
    S = {L: np.mean(CAP["share"][L], axis=0) for L in full}           # [T]
    CAP["k"] = {}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    print("windows done", f"{time.time() - t0:.0f}s", f"peak RSS {rss:.2f} GB", flush=True)

    ref = {L: med(K[L][:, REF[0]:REF[1]]) for L in full}
    R = {"model": "mlx-community/Qwen3.5-0.8B-4bit", "softmax_attention_layers": full, "windows": len(wins),
         "tokens_per_window": T, "ppl_512_token_windows": round(float(np.exp(np.mean(nll))), 3),
         "head_dim": D, "rotated_channels_per_head": rot, "low_freq_pairs": f"{int(low.sum())} of {rot // 2}"}
    mean = lambda v: round(float(np.mean(v)), 4)
    R["bias_share_late"] = mean([share(K[L][:, REF[0]:REF[1]]) for L in full])
    R["bias_share_late_per_layer"] = {L: round(share(K[L][:, REF[0]:REF[1]]), 4) for L in full}
    R["drift"] = {f"{a}-{b}": {"dist": mean([dist(med(K[L][:, a:b]), ref[L]) for L in full]),
                               "cos": mean([cos(med(K[L][:, a:b]), ref[L]) for L in full])} for a, b in BANDS}
    R["split_half_noise"] = mean([dist(med(K[L][:, 256:384]), med(K[L][:, 384:512])) for L in full])
    rng = np.random.default_rng(0)
    nb = {}
    for a, b in BANDS:
        w = min(b - a, 128)
        ds = []
        for _ in range(5):
            idx = 256 + rng.permutation(128)[:w]
            ds.append(mean([dist(med(K[L][:, idx]), med(K[L][:, 384:512])) for L in full]))
        nb[f"{a}-{b}"] = round(float(np.mean(ds)), 4)
    R["null_by_band"] = nb
    R["rotated_share_of_channels"] = round(rot / D, 4)
    R["rotated_share_of_bias"] = mean([frac_in(ref[L], mask_rot) for L in full])
    R["rotated_share_of_key_energy"] = mean([frac_in(np.sqrt((K[L][:, REF[0]:REF[1]].reshape(-1, KH * D).astype(np.float32) ** 2).mean(0)), mask_rot) for L in full])
    R["low_freq_share_of_bias"] = mean([frac_in(ref[L], mask_low) for L in full])
    R["low_freq_share_of_rotated_bias"] = mean([frac_in(ref[L][mask_rot], mask_low[mask_rot]) for L in full])
    R["low_freq_share_of_rotated_channels"] = round(float(low.sum()) / (rot // 2), 4)
    early = {L: med(K[L][:, 1:16]) for L in full}
    R["rotated_share_of_drift_1_16"] = mean([frac_in(early[L] - ref[L], mask_rot) for L in full])
    sh = np.mean([S[L] for L in full], axis=0)
    R["first_token_share"] = {f"{a}-{b}": round(float(sh[a:b].mean()), 4) for a, b in BANDS}
    R["first_token_share_per_layer_128_256"] = {L: round(float(S[L][128:256].mean()), 4) for L in full}

    counts = np.bincount(np.asarray(ids), minlength=max(ids) + 1)
    top = np.argsort(-counts)[:NFIRST]
    for j in range(0, len(top), 256):
        model(mx.array(top[j:j + 256].reshape(-1, 1)))
        mx.clear_cache()
    K0 = {L: np.concatenate(CAP["k"][L])[:, 0] for L in full}        # [NFIRST, KH*D]
    m0 = {L: med(K0[L]) for L in full}
    R["first"] = {"tokens": int(len(top)), "bias_share_first": mean([share(K0[L]) for L in full]),
                  "cos_first_vs_ref": mean([cos(m0[L], ref[L]) for L in full]),
                  "dist_first_vs_ref": mean([dist(m0[L], ref[L]) for L in full])}
    line = {}
    for a, b in BANDS:
        ts = []
        for L in full:
            d, u = med(K[L][:, a:b]) - ref[L], m0[L] - ref[L]
            ts.append(float(d @ u / (u @ u)))
        line[f"{a}-{b}"] = mean(ts)
    R["first"]["along_line_t"] = line
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    R["peak"] = f"peak RSS {rss:.2f} GB"
    R["seconds"] = round(time.time() - t0)
    name = "gated_bias_smoke" if SMOKE else "gated_bias"
    json.dump(R, open(f"results/{name}.json", "w"), indent=1)
    print("wrote", name, R["peak"], flush=True)


if __name__ == "__main__":
    main()
