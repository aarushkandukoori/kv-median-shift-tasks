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

## Run

Needs `torch`, `transformers` (5.x), `numpy`, `pyarrow`, `matplotlib`, and Qwen3-0.6B, WikiText-2 and GSM8K in the
local Hugging Face cache. Runs on an Apple GPU, CUDA or CPU.

    python3 calib.py medians && python3 calib.py fit
    python3 selftest.py [path to the released GHA repo]
    python3 ppl.py 128 && python3 ppl.py 128 --first
    python3 gsm8k.py 60
    python3 value_sink_check.py && python3 key_ph_check.py && python3 key_scores.py
    python3 check_release.py <path to the released GHA repo>
    python3 summarize.py

Made by Aarush Kandukoori
