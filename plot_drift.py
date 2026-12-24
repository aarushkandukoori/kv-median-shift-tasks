"""Summary table and figure for key_drift.py. Usage: python3 plot_drift.py -> results/key_drift_summary.json, fig_drift.*"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("results/key_drift.json"))
C = np.load("results/key_drift_curves.npz")
BLUE, ORANGE, GRAY = "#0072B2", "#D55E00", "#777777"
bands = list(R["normal"]["bands"])
mid = [np.sqrt(max(int(a), 0.5) * int(b)) for a, b in (k.split("-") for k in bands)]


def band_table(run):
    out = {}
    for k in bands:
        b = R[run]["bands"][k]
        c, d = np.array(b["cos_per_layer"]), np.array(b["dist_per_layer"])
        out[k] = {"cos_mean": round(float(c[1:].mean()), 4), "cos_min": round(float(c[1:].min()), 4),
                  "cos_min_layer": int(c[1:].argmin()) + 1, "dist_mean": round(float(d[1:].mean()), 4)}
    return out


def share_by_band(share):                                    # share [layers, heads, T] -> mean per band
    s = share.mean((0, 1))
    return {k: round(float(s[int(k.split("-")[0]):int(k.split("-")[1])].mean()), 4) for k in bands}


S = {"note": "layers 1-27 (layer 0 keys come straight from token embeddings, so they carry no context)",
     "normal": band_table("normal"), "sink_held": band_table("sink_held"),
     "split_half_noise": {"cos_mean": round(float(np.mean(R["normal"]["split_half"]["cos_per_layer"][1:])), 4),
                          "dist_mean": round(float(np.mean(R["normal"]["split_half"]["dist_per_layer"][1:])), 4)},
     "split_half_noise_sink_held": {"dist_mean": round(float(np.mean(R["sink_held"]["split_half"]["dist_per_layer"][1:])), 4)},
     "first_token_share_normal": share_by_band(C["share_normal"]),
     "first_token_share_held": share_by_band(C["share_held"]),
     "first_token_share_target_mean": round(float(C["target"].mean()), 4),
     "key_err_2bit_group0_vs_rest_normal": [round(float(np.mean([e[0] for e in R["normal"]["key_err_2bit_by_group"]])), 4),
                                            round(float(np.mean([np.mean(e[1:]) for e in R["normal"]["key_err_2bit_by_group"]])), 4)],
     "key_err_2bit_group0_vs_rest_held": [round(float(np.mean([e[0] for e in R["sink_held"]["key_err_2bit_by_group"]])), 4),
                                          round(float(np.mean([np.mean(e[1:]) for e in R["sink_held"]["key_err_2bit_by_group"]])), 4)],
     "ppl_512_token_windows": {"normal": round(R["normal"]["ppl"], 3), "sink_held": round(R["sink_held"]["ppl"], 3)},
     "checks": {k: R[k] for k in R if k.startswith("check")}}
dn = np.array([S["normal"][k]["dist_mean"] for k in bands]); dh = np.array([S["sink_held"][k]["dist_mean"] for k in bands])
S["drift_left_when_held_pct_by_band"] = {k: round(float(100 * h / n), 1) for k, n, h in zip(bands, dn, dh)}
json.dump(S, open("results/key_drift_summary.json", "w"), indent=1)
print(json.dumps(S, indent=1))

fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
ax[0].plot(mid, dn, "o-", color=BLUE, label="model as is")
ax[0].plot(mid, dh, "s--", color=ORANGE, label="first-token share held")
ax[0].axhline(S["split_half_noise"]["dist_mean"], color=GRAY, lw=1, ls=":", label="noise floor (256-383 vs 384-511)")
ax[0].set_xscale("log"); ax[0].set_xlabel("token position in the window (band)")
ax[0].set_ylabel("distance of band median key\nfrom later-token median")
ax[0].legend(fontsize=7, frameon=False)
s_n = C["share_normal"].mean((0, 1)); s_h = C["share_held"].mean((0, 1)); t = np.arange(1, len(s_n))
ax[1].plot(t, s_n[1:], color=BLUE, label="model as is")
ax[1].plot(t, s_h[1:], color=ORANGE, ls="--", label="first-token share held")
ax[1].set_xscale("log"); ax[1].set_xlabel("query position in the window")
ax[1].set_ylabel("attention on the first token\n(mean over layers and heads)")
ax[1].set_ylim(0, 1); ax[1].legend(fontsize=7, frameon=False)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle("Qwen3-0.6B, pre-RoPE keys, 32 WikiText-2 windows of 512 tokens (pilot)", fontsize=9)
fig.tight_layout()
fig.savefig("results/fig_drift.pdf"); fig.savefig("results/fig_drift.png", dpi=150)
