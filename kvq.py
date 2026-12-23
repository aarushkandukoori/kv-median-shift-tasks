"""2-bit KV-cache fake quantization for Qwen3 with pre-RoPE keys and independent prefill.

Setting (as in the released GHA code, kv_quant.py): asymmetric round-to-nearest, keys per channel in groups of
128 tokens, values per token in groups of 128 channels, one full-width (num_kv_heads * head_dim) Hadamard per layer.
Independent prefill: the prompt runs unquantized, then every layer's cached K (quantized before RoPE, RoPE applied
after) and V are replaced by their quantized versions. Decode steps are not quantized.

Methods (the value transform; keys are quantized directly, per channel, unless the name starts with K+V)
  direct      - quantize as is
  rht         - y = H (x * signs), Rademacher signs from a seed, one vector for all layers (and for K and V)
  gha         - y = H (x[perm] * signs), perm and signs fitted by GHA on a WikiText median, per layer
  shift + X   - subtract the WikiText value median m, quantize with X, add m back in full precision.
                Keys need no shift: per-channel groups already absorb a constant shift (see selftest.py).
  K+V X       - the same kind of transform on keys and values, as in the paper's tables
  X, first token exact - as X, with the first token's value kept in bf16 (per-token groups make this one row)
"""
import torch
import transformers.models.qwen3.modeling_qwen3 as qm
from transformers.cache_utils import DynamicCache
from gha import _build_sylvester_hadamard

BITS, BLOCK = 2, 128
_ORIG_ROPE = qm.apply_rotary_pos_emb


def qdq(x, dim, bits=BITS):
    qmax = 2 ** bits - 1
    lo, hi = x.amin(dim, keepdim=True), x.amax(dim, keepdim=True)
    s = ((hi - lo) / qmax).clamp(min=1e-12)
    return torch.round((x - lo) / s).clamp(0, qmax) * s + lo


def per_channel(x):
    """x [S, F]: groups of BLOCK tokens per channel; the token tail is its own group."""
    S, F = x.shape
    if S <= 1:
        return x
    n = S // BLOCK * BLOCK
    parts = []
    if n:
        parts.append(qdq(x[:n].reshape(n // BLOCK, BLOCK, F), 1).reshape(n, F))
    if n < S:
        parts.append(qdq(x[n:], 0))
    return torch.cat(parts) if len(parts) > 1 else parts[0]


def per_token(x):
    """x [S, F]: groups of BLOCK channels per token."""
    return qdq(x.reshape(len(x), -1, BLOCK), -1).reshape(x.shape)


class Method:
    """k_tf, v_tf: per-layer lists of (perm, signs) over the flat F channels, or None.
    k_block, v_block: None = one F-wide Hadamard (per layer, PL); 128 = one Hadamard per head (PH)."""
    def __init__(self, name, k_tf=None, v_tf=None, v_shift=None, k_block=None, v_block=None, first_exact=False):
        self.name, self.k_tf, self.v_tf, self.v_shift = name, k_tf, v_tf, v_shift
        self.k_block, self.v_block = k_block, v_block
        self.first_exact = first_exact          # keep the first token's value in bf16 (the rest quantized)


def methods(L, F, fits, medians, rht_seeds=(0,), device="cpu", kv_both=False, first=False):
    """Keys stay direct (per channel); the value transform changes. kv_both adds the paper-style runs with the same
    kind of transform on K and V. fits: npz with k_perm, k_signs, v_perm, v_signs [L, F]; medians: npz with v [L, F]."""
    def rht(seed):
        g = torch.Generator(); g.manual_seed(seed)       # as make_random_bundle in the released kv_bundle.py
        s = (torch.randint(0, 2, (F,), generator=g, dtype=torch.int64) * 2 - 1).float().to(device)
        return [(torch.arange(F, device=device), s)] * L

    def tf(site):
        return [(torch.as_tensor(fits[f"{site}_perm"][l]).long().to(device),
                 torch.as_tensor(fits[f"{site}_signs"][l]).float().to(device)) for l in range(L)]

    gk, gv = tf("k"), tf("v")
    m = torch.as_tensor(medians["v"]).float().to(device)
    out = [Method("direct"), Method("shift + direct", v_shift=m)]
    for s in rht_seeds:
        r = rht(s)
        out += [Method(f"rht seed {s}", v_tf=r), Method(f"shift + rht seed {s}", v_tf=r, v_shift=m)]
    out += [Method("gha", v_tf=gv), Method("shift + gha", v_tf=gv, v_shift=m)]
    if first:
        out = out + [Method(o.name + ", first token exact", o.k_tf, o.v_tf, o.v_shift, first_exact=True)
                     for o in out if not o.name.startswith("K+V")]
    if kv_both:
        out += [Method(f"K+V rht seed {s}", k_tf=rht(s), v_tf=rht(s)) for s in rht_seeds]
        out += [Method("K+V gha", k_tf=gk, v_tf=gv)]
    return out


class KV:
    """Hooks on a Qwen3 model. mode 'off' does nothing; mode 'raw' keeps each layer's pre-RoPE K and V of the last
    multi-token forward (plus cos and sin), so one unquantized prefill can be reused for every method."""

    def __init__(self, model):
        self.model = model
        c = model.config
        self.L, self.KH, self.D = c.num_hidden_layers, c.num_key_value_heads, c.head_dim
        self.F = self.KH * self.D
        self.dev = model.device
        self.H = _build_sylvester_hadamard(self.F, "cpu", torch.float32).to(self.dev)
        self.Hd = _build_sylvester_hadamard(self.D, "cpu", torch.float32).to(self.dev)
        self.mode, self.cur = "off", 0
        self.k, self.v, self.cs = {}, {}, None
        kv = self

        def rope(q, k, cos, sin, *a, **kw):
            if kv.mode == "raw" and k.shape[-2] > 1:
                kv.k[kv.cur] = k.detach().clone()
                kv.cs = (cos, sin)
            return _ORIG_ROPE(q, k, cos, sin, *a, **kw)

        qm.apply_rotary_pos_emb = rope
        self.handles = []
        for li, layer in enumerate(model.model.layers):
            def pre(_m, _a, _li=li):
                kv.cur = _li

            def vh(_m, _i, out, _li=li):
                if kv.mode == "raw" and out.shape[-2] > 1:
                    kv.v[_li] = out.detach().clone()
                return out
            self.handles += [layer.self_attn.register_forward_pre_hook(pre),
                             layer.self_attn.v_proj.register_forward_hook(vh)]

    def remove(self):
        qm.apply_rotary_pos_emb = _ORIG_ROPE
        for h in self.handles:
            h.remove()

    # transforms on flat [S, F] float32 tensors
    def had(self, x, block):
        if block is None:
            return x @ self.H
        return (x.reshape(len(x), -1, block) @ self.Hd).reshape(x.shape)

    def fwd(self, x, tf, block=None):
        if tf is None:
            return x
        perm, signs = tf
        return self.had(x[:, perm] * signs, block)

    def inv(self, y, tf, block=None):
        if tf is None:
            return y
        perm, signs = tf
        return (self.had(y, block) * signs)[:, torch.argsort(perm)]

    def quant_k(self, k, li, meth):
        """k [1, KH, S, D] pre-RoPE -> quantized, same shape."""
        S = k.shape[2]
        x = k[0].transpose(0, 1).reshape(S, self.F).float()
        tf = meth.k_tf[li] if meth.k_tf else None
        x = self.inv(per_channel(self.fwd(x, tf, meth.k_block)), tf, meth.k_block)
        return x.reshape(S, self.KH, self.D).transpose(0, 1)[None].to(k.dtype)

    def quant_v(self, v, li, meth):
        """v [1, S, F] (v_proj output) -> quantized, in cache layout [1, KH, S, D]."""
        S = v.shape[1]
        x = v[0].float()
        m = meth.v_shift[li] if meth.v_shift is not None else 0.0
        tf = meth.v_tf[li] if meth.v_tf else None
        x = self.inv(per_token(self.fwd(x - m, tf, meth.v_block)), tf, meth.v_block) + m
        if meth.first_exact:
            x[0] = v[0, 0].float()
        return x.reshape(S, self.KH, self.D).transpose(0, 1)[None].to(v.dtype)

    def cache(self, meth):
        """A fresh cache from the saved raw prefill: meth None = unquantized (used as a check)."""
        past = DynamicCache()
        cos, sin = self.cs
        for li in range(self.L):
            k, v = self.k[li], self.v[li]
            if meth is None:
                kq = k
                vq = v[0].reshape(-1, self.KH, self.D).transpose(0, 1)[None]
            else:
                kq, vq = self.quant_k(k, li, meth), self.quant_v(v, li, meth)
            kpost = _ORIG_ROPE(kq, kq, cos, sin)[1]
            past.update(kpost, vq.contiguous(), li)
        return past
