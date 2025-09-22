# app/services/ml_utils.py
from __future__ import annotations
import os, re
from typing import Optional

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _WS.sub(" ", (text or "")).strip()


def summarize_text(text: str, max_chars: int = 800) -> str:
    t = normalize(text)
    if len(t) <= max_chars:
        return t
    return t[: max_chars - 3] + "..."


# ---------- semantic similarity (fast & safe) ----------

_EMBEDDER = None  # lazy cache


def _get_embedder():
    """
    Try to load SentenceTransformer only if explicitly enabled.
    This avoids first-request stalls due to model downloads.
    Enable with:  set RM_USE_EMBEDDER=1  (Windows)  or  export RM_USE_EMBEDDER=1
    """
    global _EMBEDDER
    if _EMBEDDER is not None:
        return _EMBEDDER

    if os.getenv("RM_USE_EMBEDDER", "0") != "1":
        _EMBEDDER = False
        return _EMBEDDER

    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        # Will use local cache; if model is not cached this may still try to download.
        # If you need fully offline, pre-cache the model or pass a local path here.
        _EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        _EMBEDDER = False
    return _EMBEDDER


def _cosine_similar(a: str, b: str) -> Optional[float]:
    model = _get_embedder()
    if not model:
        return None
    try:
        from sentence_transformers import util  # type: ignore

        vec = model.encode([a, b], convert_to_tensor=True, normalize_embeddings=True)
        cos = float(util.cos_sim(vec[0], vec[1]).item())
        return max(0.0, min(1.0, (cos + 1.0) / 2.0))  # map [-1,1] -> [0,1]
    except Exception:
        return None


def semantic_score(a: str, b: str) -> float:
    """
    Returns [0,1]. Uses ST model if available, otherwise falls back to Jaccard overlap.
    """
    a = normalize(a)
    b = normalize(b)
    if not a or not b:
        return 0.0

    cos = _cosine_similar(a, b)
    if cos is not None:
        return cos

    # Very fast fallback
    sa, sb = set(a.lower().split()), set(b.lower().split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


# Back-compat alias some files may import
def score_similarity(a: str, b: str) -> float:
    return semantic_score(a, b)
