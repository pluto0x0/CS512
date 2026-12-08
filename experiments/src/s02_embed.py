"""Step 2: embed all unique texts (node prompts + tasks) once and cache to disk.

usage: python s02_embed.py [minilm|openai]
  minilm : local sentence-transformers/all-MiniLM-L6-v2 (384-d, free)   -> cache/emb_minilm.npy
  openai : text-embedding-3-small via OpenAI-compatible API in ../.env  -> cache/emb_openai.npy
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)
texts = json.load(open(ROOT / "data" / "processed" / "texts.json", encoding="utf-8"))
which = sys.argv[1] if len(sys.argv) > 1 else "minilm"
t0 = time.time()

if which == "minilm":
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
    emb = m.encode(texts, batch_size=128, show_progress_bar=True, normalize_embeddings=True)
elif which == "openai":
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(ROOT.parent / ".env")
    # key/base url are read from env only; never printed
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), base_url=os.environ.get("OPENAI_BASE_URL"))
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    clipped = [enc.decode(enc.encode(t or " ")[:8000]) for t in texts]
    ntok = sum(min(len(enc.encode(t or " ")), 8000) for t in texts)
    out = []
    for i in range(0, len(clipped), 256):
        r = client.embeddings.create(model="text-embedding-3-small", input=clipped[i:i + 256])
        out += [d.embedding for d in r.data]
    emb = np.asarray(out, dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    print(f"tokens embedded: {ntok}  est. cost @ $0.02/1M: ${ntok * 0.02 / 1e6:.4f}")
else:
    raise SystemExit("unknown encoder")

np.save(CACHE / f"emb_{which}.npy", emb.astype(np.float32))
print(which, emb.shape, f"{time.time() - t0:.1f}s")
