"""Data from the local Hugging Face cache: WikiText-2 windows and GSM8K prompts."""
import glob, os, random, re
import numpy as np
import pyarrow.parquet as pq

HUB = os.path.expanduser("~/.cache/huggingface/hub")
MODEL = "Qwen/Qwen3-0.6B"


def snapshot(repo):
    return sorted(glob.glob(f"{HUB}/{repo}/snapshots/*"))[0]


def wiki_ids(tok, split):
    f = snapshot("datasets--Salesforce--wikitext") + f"/wikitext-2-raw-v1/{split}-00000-of-00001.parquet"
    text = pq.read_table(f)["text"].to_pylist()
    ids = []
    for i in range(0, len(text), 2000):                      # encode in blocks to keep memory low
        ids.extend(tok("\n\n".join(text[i:i + 2000]) + "\n\n")["input_ids"])
    return ids


def calib_windows(tok, n=32, length=1024, seed=0):
    """n non-overlapping WikiText-2 train windows (fixed grid, shuffled with a seed)."""
    ids = wiki_ids(tok, "train")
    starts = list(range(0, len(ids) - length, length))
    random.Random(seed).shuffle(starts)
    return [np.array(ids[s:s + length]) for s in starts[:n]]


def test_windows(tok, n, length):
    """The first n consecutive non-overlapping WikiText-2 test windows."""
    ids = wiki_ids(tok, "test")
    return [np.array(ids[i * length:(i + 1) * length]) for i in range(min(n, len(ids) // length))]


# GSM8K as in the released eval_gsm8k.py: 5-shot chain of thought, first 5 train rows as examples,
# chat template with thinking off, the prediction is the last number in the output.
INSTRUCTION = "\n\nSolve this step by step, then give the final answer on a new line as: #### <number>."
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def gsm8k(split):
    f = glob.glob(snapshot("datasets--openai--gsm8k") + f"/main/{split}-*.parquet")[0]
    return pq.read_table(f).to_pylist()


def norm_num(s):
    m = _NUM.search(s.replace(",", ""))
    if not m:
        return s.strip()
    v = m.group(0)
    return v.rstrip("0").rstrip(".") if "." in v else v


def gold(answer):
    return norm_num(answer.split("####")[-1].strip())


def pred(text):
    nums = _NUM.findall(text.replace(",", ""))
    return norm_num(nums[-1]) if nums else ""


def gsm8k_prompt(tok, question, shots):
    msgs = []
    for q, a in shots:
        msgs += [{"role": "user", "content": q + INSTRUCTION}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": question + INSTRUCTION})
    return tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True,
                                   enable_thinking=False)["input_ids"]
