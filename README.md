# Value median shift for 2-bit KV quantization - a task-level pilot on Qwen3-0.6B

Does taking the value median out before 2-bit value quantization help on real tasks, and how do random Hadamard
signs (RHT) and Greedy Hadamard Alignment (GHA) compare there? Based on Ye et al.'s GHA
([paper](https://arxiv.org/abs/2612.01389), [code](https://github.com/intel-samples/AACL-2026-Greedy-Hadamard-Alignment-Quantization));
`gha.py` is their released file (MIT, see `LICENSE-gha`). Pilot results on one small model.

## Setting

- Qwen3-0.6B in bf16. 2-bit asymmetric round-to-nearest as in the released `kv_quant.py`: keys per channel in groups of
  128 tokens, quantized before RoPE; values per token in groups of 128 channels. Independent prefill - the prompt runs
  unquantized, then its cache is replaced by the quantized one; decode steps stay unquantized.
- Value transforms - direct, RHT (one sign vector over the 1024 flat channels, seeds 0 to 2) or GHA (fitted per layer on
  the WikiText median), each with or without the median shift (subtract the per-layer value median, quantize, add it
  back in full precision), and with or without the first token's value kept in bf16. Keys are direct in the main runs.
- Calibration - 32 WikiText-2 train windows of 1024 tokens. Perplexity - 128 WikiText-2 test windows, 1024 quantized
  context tokens, then 255 tokens scored. GSM8K - 5-shot chain of thought as in the released `eval_gsm8k.py`, first 60
  test questions.

## Results (saved in `results/`)

| Values | as is | + median shift | first token exact | + shift, first token exact |
|---|---|---|---|---|
| direct | 22.57 | 45.37 | 21.82 | 21.67 |
| RHT (3 seeds) | 21.69 +- 0.08 | 24.28 +- 0.40 | 21.44 +- 0.02 | 21.38 +- 0.04 |
| GHA | 21.57 | 25.12 | 21.46 | 21.41 |

WikiText-2 perplexity, bf16 without quantization 18.72.

- The median shift lowers value MSE but raises perplexity, on every one of the 128 windows for GHA and direct values.
  The first token takes about 62% of the attention from later queries and has a small value; the shift makes its
  error larger (`results/value_sink_check.json`). Keeping that one value in bf16 removes the harm, and then the shift
  helps only a little.
- GSM8K, first 60 questions, correct answers - bf16 25, direct 6, RHT 11, GHA 16; the shift moves no method by more
  than 2 answers (`results/summary.json`).
- Keys - any Hadamard on the keys (per layer or per head) breaks this model at 2 bits, with perplexity in the tens to
  thousands, although the key MSE is about the same as direct. The released `kv_quant.py` gives the same
  (`results/check_release.json`, `results/key_ph_check.json`, `results/key_scores.json`).

![perplexity](results/fig_ppl.png)
![gsm8k](results/fig_gsm8k.png)

## Follow-up pilot - why do pre-RoPE keys drift over the first tokens?

The median pre-RoPE key of a window's first tokens sits away from the median of later tokens, and the gap closes
slowly with position. RoPE scores depend only on relative position, so the drift must come from how much context a
token has. `key_drift.py` tests one candidate cause, the first token's share of attention (the attention sink),
which falls from about 0.84 at the second token to about 0.49 by positions 128 to 255. It holds that share at its
late-window average for every query and measures the drift again.

- Setting - Qwen3-0.6B in bf16, 32 WikiText-2 test windows of 512 tokens, eager attention written out in the
  script (same logits as the stock model up to bf16 rounding; 97.7% of top-1 tokens agree on a check window).
  Drift per band = |median key of the band - median key of positions 256 to 511| / |the latter|, keys of all KV
  heads flattened, mean over layers 1 to 27. Split-half noise floor 0.056.
- Result - at positions 4 to 127, holding the share changes the drift little: it keeps 84% to 101% of its size
  (`results/key_drift_summary.json`), while perplexity on these windows goes from 26.2 to 44.1, so the change does
  reach the model's output. The sink share explains little of the drift there in this pilot. Position 1 is the
  exception: with the share held, its drift grows from 0.48 to 1.25.
- Side number - with 2-bit per-channel keys (groups of 128 tokens), the first group has a relative key error of
  6.68% against 5.55% for later groups. This pilot does not separate the first token from the drift there.

![drift](results/fig_drift.png)

    python3 key_drift.py 32 && python3 plot_drift.py

## Second follow-up - where does the shared key bias come from?

A first split of the shared pre-RoPE key bias into parts: what the network gives a token with no context, what
builds up from the tokens before it, what the norm layers add, and whether a gated-attention model has it too.
Bias = channel median of the pre-RoPE keys (k_norm output, all KV heads flattened). Bias share = |median|^2 / mean
|key|^2 (1 = every key is the same vector). Drift = |band median - median of positions 256 to 511| / |that median|.
Each band also gets a same-size noise level (random late positions of the same count). Means over layers 1 to 27,
32 WikiText-2 test windows of 512 tokens (`results/bias_split.json`, `results/gated_bias.json`). Pilot results on
small models.

- First token alone - run on its own, any of the 2048 most frequent tokens gives almost the same key (bias share
  0.999), so this part comes from the network. It points elsewhere than the late bias (cosine 0.23). Later bands
  lean toward it only a little (t = 0.15 at position 1, 0.04 at positions 64 to 127, where 1 would be the
  first-token key), and only about a fifth of their drift lies along that direction.
- Tokens before - with 4, 16 or 64 real text tokens in front, the drift matches plain windows at the same number of
  tokens in (0.22 vs 0.23 at the first window token with 64 before). With 64 repeated `<|endoftext|>` or newline
  tokens in front it does not shrink: the first real token after `<|endoftext|>` is about as far off as a true
  first token (1.25 to 1.28 vs 1.29), and even positions 128 to 255 stay at 0.30 against 0.07 in plain windows. So the
  drift follows how much real context came before, and filler tokens do not count.
- Norm layers - with k_norm's learned scale divided out, the bias share drops from 0.72 to 0.49 and the drift stays.
  The low-frequency rotary pairs (period longer than the 40960-token context, 23 of 64 pairs) hold 83% of the bias
  after the scale and 40% before it, about their share of channels (36%). The scale is larger there (mean |scale|
  2.76 vs 1.76). So the scale is what puts the bias in the low-frequency pairs.
- Architecture alone - with random weights the first-token key has no shared part (bias share 0.002); a smaller
  bias (0.16 late) builds up with position, spread evenly over the channels.
- What writes it - the mean key before k_norm splits exactly into what each part wrote to the residual stream
  (direct path, 8 windows; its direction matches the median at cosine 0.98). Attention outputs write 66% of the
  bias and 69% of the drift, MLPs the rest, the embedding about 0. In layers 1 to 10 layer 0's attention output is
  the largest single writer.
- Gated attention - Qwen3.5-0.8B (4-bit MLX; 6 softmax-attention layers with an output gate, the rest linear
  attention, 64 of 256 channels rotated) has almost no attention sink (0.05 on the first token for queries 128 to
  255, against 0.49 in Qwen3-0.6B from `key_drift.py`) but still has a fixed first-token key (bias share 0.94), a shared bias (0.34)
  and a drift above noise up to position 127. It differs from Qwen3-0.6B in many ways, so this is not a controlled
  comparison; the 1B baseline and gated checkpoints of Qiu et al.
  ([QwQZh/gated_attention](https://huggingface.co/QwQZh/gated_attention)) would be.

![bias split](results/fig_bias_split.png)
![prefix](results/fig_prefix.png)

    python3 bias_split.py 32 && python3 gated_bias.py 32 && python3 plot_bias_split.py

Related - rotary offset features in low-frequency pairs ([Jonasson 2025](https://arxiv.org/abs/2503.01832)); sink
tokens as near-constant vectors held in low-frequency pairs ([Chen et al. 2026](https://arxiv.org/abs/2606.02288));
gated attention without a sink ([Qiu et al. 2025](https://arxiv.org/abs/2505.06708)).

## Run

Needs `torch`, `transformers` (5.x), `numpy`, `pyarrow`, `matplotlib`, and Qwen3-0.6B, WikiText-2 and GSM8K in the
local Hugging Face cache (`gated_bias.py` also needs `mlx-lm` and mlx-community/Qwen3.5-0.8B-4bit). Runs on an Apple GPU, CUDA or CPU.

    python3 calib.py medians && python3 calib.py fit
    python3 selftest.py [path to the released GHA repo]
    python3 ppl.py 128 && python3 ppl.py 128 --first
    python3 gsm8k.py 60
    python3 value_sink_check.py && python3 key_ph_check.py && python3 key_scores.py
    python3 check_release.py <path to the released GHA repo>
    python3 summarize.py

Made by Aarush Kandukoori
