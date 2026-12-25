"""Figures for bias_split.py and gated_bias.py. Usage: python3 plot_bias_split.py -> results/fig_bias_split.*, fig_prefix.*"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("results/bias_split.json"))
G = json.load(open("results/gated_bias.json"))
BLUE, ORANGE, GREEN, PINK, GRAY, SKY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#777777", "#56B4E9"
bands = list(R["plain"]["drift"])
mid = {k: np.sqrt(max(int(k.split("-")[0]), 0.5) * int(k.split("-")[1])) for k in bands}


def line(ax, curve, color, label, ls="-", marker="o", shift=0):
    ks = [k for k in bands if k in curve]
    ax.plot([mid[k] + shift for k in ks], [curve[k]["dist"] for k in ks], ls, color=color, marker=marker, ms=4, label=label)


# Figure 1: drift by position for the parts, the first-token line, and the attention sink
S = json.load(open("results/key_drift_summary.json"))["first_token_share_normal"]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.7))
ax = axs[0]
for curve, null, color, label, ls, mk in [
        (R["plain"]["drift"], R["plain"]["null_by_band"], BLUE, "Qwen3-0.6B", "-", "o"),
        (R["no_gamma"]["drift"], R["no_gamma"]["null_by_band"], SKY, "Qwen3-0.6B, before k_norm scale", "--", "s"),
        (R["random_init"]["drift"], R["random_init"]["null_by_band"], GRAY, "Qwen3-0.6B, random weights", ":", "^"),
        (G["drift"], G["null_by_band"], ORANGE, "Qwen3.5-0.8B (gated)", "-", "D")]:
    line(ax, curve, color, label, ls=ls, marker=mk)
    ax.plot([mid[k] for k in bands], [null[k] for k in bands], color=color, lw=0.8, alpha=0.45)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("position in the window (band middle)")
ax.set_ylabel("|band median - late median| / |late median|")
ax.set_title("(a) Drift; thin lines = same-size noise", fontsize=10)
ax.legend(fontsize=7, frameon=False, loc="lower left")

ax = axs[1]
ks = bands[1:]
ax.plot([mid[k] for k in ks], [R["first"]["along_line"][k]["t"] for k in ks], "-o", color=BLUE, ms=4, label="Qwen3-0.6B")
ax.plot([mid[k] for k in ks], [G["first"]["along_line_t"][k] for k in ks], "-D", color=ORANGE, ms=4,
        label="Qwen3.5-0.8B (gated)")
ax.axhline(0, color="black", lw=0.6)
ax.set_xscale("log"); ax.set_ylim(-0.05, 1.05)
ax.set_xlabel("position in the window (band middle)")
ax.set_ylabel("t: 1 = first-token median, 0 = late median")
ax.set_title("(b) How far each band leans to the first-token key", fontsize=10)
ax.legend(fontsize=7, frameon=False)

ax = axs[2]
ax.plot([mid[k] for k in ks], [S[k] for k in ks], "-o", color=BLUE, ms=4, label="Qwen3-0.6B (all 28 layers)")
ax.plot([mid[k] for k in ks], [G["first_token_share"][k] for k in ks], "-D", color=ORANGE, ms=4,
        label="Qwen3.5-0.8B (6 gated layers)")
ax.set_xscale("log"); ax.set_ylim(0, 1)
ax.set_xlabel("query position (band middle)")
ax.set_ylabel("attention on the first token")
ax.set_title("(c) Attention sink", fontsize=10)
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig("results/fig_bias_split.pdf"); fig.savefig("results/fig_bias_split.png", dpi=160)

# Figure 2: prefix test
fig, axs = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
for ax, P in zip(axs, ["4", "64"]):
    line(ax, R["plain"]["drift"], BLUE, "no prefix")
    line(ax, R["plain_shifted"][P], GRAY, f"no prefix, positions {P} later (count-matched)", ls=":", marker="^")
    line(ax, R["prefix"]["text"][P], GREEN, f"{P} real text tokens before", ls="--", marker="s")
    line(ax, R["prefix"]["endoftext"][P], ORANGE, f"{P} x <|endoftext|> before", marker="D")
    line(ax, R["prefix"]["newline"][P], PINK, f"{P} x newline before", ls="-.", marker="v")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("position in the window, after the prefix")
    ax.set_title(f"Prefix of {P} tokens")
    ax.legend(fontsize=7, frameon=False)
axs[0].set_ylabel("drift vs late median of plain windows")
fig.tight_layout()
fig.savefig("results/fig_prefix.pdf"); fig.savefig("results/fig_prefix.png", dpi=160)
print("ok")
