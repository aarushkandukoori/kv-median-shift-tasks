import os, resource
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
# Apple GPU memory: reclaim cached blocks early and stop at a hard cap (generation grows the cache one token at a time)
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.1")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.2")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from data import MODEL

DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def load(attn="sdpa"):
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation=attn).to(DEV)
    model.eval()
    model.generation_config.max_length = None
    return tok, model


def peak():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return f"peak RSS {r / 1e9:.2f} GB"


def empty():
    if DEV == "mps":
        torch.mps.empty_cache()
