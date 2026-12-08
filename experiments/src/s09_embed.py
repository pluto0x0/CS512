"""v3 item 2: embed all unique texts with stronger *local* frozen encoders (no API).

usage: python s09_embed.py bge e5 gte qwen3
  bge   : BAAI/bge-large-en-v1.5        (1024-d, 512 tokens)
  e5    : intfloat/e5-large-v2          (1024-d, 512 tokens, "query: " prefix, symmetric use)
  gte   : thenlper/gte-large            (1024-d, 512 tokens)
  qwen3 : Qwen/Qwen3-Embedding-0.6B     (1024-d, run with 1024 tokens; decoder-based, last-token pooling)
-> cache/emb_<name>.npy, rows aligned with data/processed/texts.json (same order as emb_minilm.npy)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
texts = json.load(open(ROOT / "data" / "processed" / "texts.json", encoding="utf-8"))
texts = [t if t else " " for t in texts]
ENC = {
    "bge": ("BAAI/bge-large-en-v1.5", 512, ""),
    "e5": ("intfloat/e5-large-v2", 512, "query: "),
    "gte": ("thenlper/gte-large", 512, ""),
    "qwen3": ("Qwen/Qwen3-Embedding-0.6B", 1024, ""),
}
for name in sys.argv[1:]:
    hf, L, prefix = ENC[name]
    t0 = time.time()
    kw = {"model_kwargs": {"torch_dtype": torch.float16}} if name == "qwen3" else {}
    m = SentenceTransformer(hf, device="cuda", **kw)
    m.max_seq_length = L
    tok = m.tokenizer
    ntrunc = sum(len(tok(prefix + t, add_special_tokens=True)["input_ids"]) > L for t in texts)
    emb = m.encode([prefix + t for t in texts], batch_size=32, show_progress_bar=False, normalize_embeddings=True)
    np.save(ROOT / "cache" / f"emb_{name}.npy", emb.astype(np.float32))
    print(name, hf, emb.shape, f"truncated {ntrunc}/{len(texts)} texts at {L} tokens", f"{time.time() - t0:.1f}s",
          flush=True)
    del m; torch.cuda.empty_cache()
