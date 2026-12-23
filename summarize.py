"""Tables and figures from results/ppl.json, results/ppl_first.json and results/gsm8k.jsonl
-> results/summary.json, results/fig_ppl.(png|pdf), results/fig_gsm8k.(png|pdf)"""
import json, math
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P, P1 = json.load(open("results/ppl.json")), json.load(open("results/ppl_first.json"))
assert P["windows"] == P1["windows"]
nll = {k: np.array(v) for k, v in {**P["nll_per_window"], **P1["nll_per_window"]}.items()}
ntok, cont = P["scored_tokens"], P["cont"]
ppl = lambda k: math.exp(nll[k].sum() / ntok)
S = {"ppl": {"windows": P["windows"], "scored_tokens": ntok, "bf16": round(ppl("bf16"), 3)}}


def cell(name):
    """ppl of a method; RHT names are averaged over seeds 0-2 (mean, sample std, per seed)."""
    if "rht" in name:
        v = [ppl(name.replace("rht", f"rht seed {s}")) for s in range(3)]
        return {"mean": round(float(np.mean(v)), 3), "std": round(float(np.std(v, ddof=1)), 3),
                "seeds": [round(x, 3) for x in v]}
    return round(ppl(name), 3)


for base in ("direct", "rht", "gha"):
    for pre in ("", "shift + "):
        for post in ("", ", first token exact"):
            S["ppl"][pre + base + post] = cell(pre + base + post)
S["ppl"]["K+V rht"] = cell("K+V rht")
S["ppl"]["K+V gha"] = cell("K+V gha")


def paired(a, b):
    """per-window difference in log perplexity, a minus b"""
    d = (nll[a] - nll[b]) / (cont - 1)
    return {"mean diff in log ppl": round(float(d.mean()), 4), "windows where first is lower": int((d < 0).sum()),
            "of": len(d)}


S["ppl paired"] = {f"{a} vs {b}": paired(a, b) for a, b in [
    ("gha", "rht seed 0"), ("gha", "direct"), ("shift + gha", "gha"), ("shift + direct", "direct"),
    ("gha, first token exact", "gha"), ("shift + gha, first token exact", "gha, first token exact"),
    ("shift + gha, first token exact", "gha"), ("shift + rht seed 0, first token exact", "rht seed 0, first token exact"),
    ("shift + direct, first token exact", "direct, first token exact")]}

rows = [json.loads(l) for l in open("results/gsm8k.jsonl")]
by = defaultdict(dict)
for r in rows:
    by[r["method"]][r["i"]] = r
common = sorted(set.intersection(*[set(v) for v in by.values()]))
G = {"questions": len(common)}
for m, d in by.items():
    sc = [d[i]["score"] for i in common]
    G[m] = {"correct": int(sum(sc)), "accuracy": round(sum(sc) / len(common), 4),
            "hit 256-token cap": int(sum(d[i]["new_tokens"] >= 256 for i in common))}


def mc(a, b):
    """questions only a got right, only b got right, exact two-sided sign test"""
    x = sum(by[a][i]["score"] and not by[b][i]["score"] for i in common)
    y = sum(by[b][i]["score"] and not by[a][i]["score"] for i in common)
    n = x + y
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n) if n else 1.0
    return {"only first right": x, "only second right": y, "sign test p": round(p, 4)}


G["paired"] = {f"{a} vs {b}": mc(a, b) for a, b in [
    ("gha", "rht seed 0"), ("gha", "direct"), ("shift + gha", "gha"), ("shift + rht seed 0", "rht seed 0"),
    ("shift + direct", "direct"), ("gha, first token exact", "gha"),
    ("shift + gha, first token exact", "gha, first token exact"), ("shift + gha, first token exact", "gha"),
    ("bf16", "gha")] if a in by and b in by}
S["gsm8k"] = G
json.dump(S, open("results/summary.json", "w"), indent=1)
print(json.dumps(S, indent=1))

# Figure 1 - perplexity. Okabe-Ito colors.
C = ["#0072B2", "#E69F00", "#009E73", "#D55E00"]
V = [("", "", "as is"), ("shift + ", "", "+ median shift"), ("", ", first token exact", "first token exact"),
     ("shift + ", ", first token exact", "+ shift, first token exact")]
fig, ax = plt.subplots(figsize=(7.2, 3.3))
x = np.arange(3)
w = 0.2
for j, (pre, post, lab) in enumerate(V):
    vals, err = [], []
    for base in ("direct", "rht", "gha"):
        c = S["ppl"][pre + base + post]
        vals.append(c["mean"] if isinstance(c, dict) else c)
        err.append(c["std"] if isinstance(c, dict) else 0)
    xs = x + (j - 1.5) * w
    ax.bar(xs, vals, w, yerr=err, capsize=2, color=C[j], label=lab)
    for xi, v in zip(xs, vals):
        ax.text(xi, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5)
ax.axhline(S["ppl"]["bf16"], color="black", ls="--", lw=1, label=f"bf16, no quantization ({S['ppl']['bf16']:.1f})")
ax.set_xticks(x, ["Direct values", "RHT values (3 seeds)", "GHA values"])
ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("WikiText-2 perplexity")
ax.set_ylim(15, max(30, S["ppl"]["shift + direct"] + 3) if S["ppl"]["shift + direct"] < 60 else 60)
ax.legend(fontsize=7, ncol=2, loc="upper right", frameon=False)
ax.set_title("2-bit prompt cache, keys direct; bars - mean, whiskers - std over RHT seeds", fontsize=8)
fig.tight_layout()
fig.savefig("results/fig_ppl.png", dpi=200)
fig.savefig("results/fig_ppl.pdf")

# Figure 2 - GSM8K
names = [("bf16", "bf16"), ("direct", "Direct"), ("shift + direct", "Direct\n+ shift"), ("rht seed 0", "RHT"),
         ("shift + rht seed 0", "RHT\n+ shift"), ("gha", "GHA"), ("shift + gha", "GHA\n+ shift"),
         ("gha, first token exact", "GHA\nfirst exact"), ("shift + gha, first token exact", "GHA + shift\nfirst exact")]
names = [(k, l) for k, l in names if k in G]
acc = [100 * G[k]["accuracy"] for k, _ in names]
n = G["questions"]
ci = [100 * 1.96 * math.sqrt(a / 100 * (1 - a / 100) / n) for a in acc]
col = []
for k, _ in names:
    if k == "bf16":
        col.append("#000000")
    else:
        col.append(C[(1 if "shift" in k else 0) + (2 if "first" in k else 0)])
fig, ax = plt.subplots(figsize=(7.2, 3.1))
ax.bar(range(len(names)), acc, color=col, yerr=ci, capsize=2)
for i, a in enumerate(acc):
    ax.text(i, a + ci[i] + 2.5, f"{a:.0f}", ha="center", fontsize=7)
ax.set_xticks(range(len(names)), [l for _, l in names], fontsize=7)
ax.set_ylabel(f"GSM8K accuracy, % (first {n})")
ax.set_ylim(0, 100)
fig.tight_layout()
fig.savefig("results/fig_gsm8k.png", dpi=200)
fig.savefig("results/fig_gsm8k.pdf")
