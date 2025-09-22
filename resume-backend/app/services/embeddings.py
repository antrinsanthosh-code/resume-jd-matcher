# app/services/embeddings.py
from __future__ import annotations
import re
import numpy as np

_TOKEN = re.compile(r"[A-Za-z0-9_]+")

def embed_text(text: str, dim: int = 256) -> list[float]:
    """
    Super-light 'hash' embedding (no Torch). Good for wiring & demos.
    Later you can swap this for sentence-transformers / OpenAI / Ollama.
    """
    vec = np.zeros(dim, dtype=np.float32)
    for tok in _TOKEN.findall(text.lower()):
        vec[hash(tok) % dim] += 1.0
    n = np.linalg.norm(vec)
    if n:
        vec /= n
    return vec.tolist()
