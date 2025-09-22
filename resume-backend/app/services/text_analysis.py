# app/services/text_analysis.py
from __future__ import annotations
import re
from collections import Counter
from typing import List

# very small stopword list; extend as you like
STOP = {
    "the","a","an","and","or","to","of","for","in","on","at","by","with",
    "is","are","was","were","be","been","being","as","that","this","it",
    "from","into","about","over","under","we","you","they","i","me","my",
    "our","their","your","them","us"
}

WS = re.compile(r"\s+")
TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_+#.-]{1,}")

def _clean(text: str) -> str:
    return WS.sub(" ", (text or "").strip())

def make_overview(text: str, max_chars: int = 280) -> str:
    """Return a short, cleaned preview of the text."""
    t = _clean(text)
    return t if len(t) <= max_chars else t[: max_chars - 3] + "..."

def extract_keywords(text: str, top_k: int = 20) -> List[str]:
    """Very light keyword extractor (token freq – stopwords)."""
    words = [m.group(0).lower() for m in TOKEN.finditer(text or "")]
    words = [w for w in words if w not in STOP]
    # keep alnum-ish skills like 'c++', 'node.js', 'react', 'ms-sql'
    counts = Counter(words)
    # keep order by frequency then alpha
    items = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    return [w for w, _ in items[:top_k]]

# --- Backward-compat names (old routers may import these) ---
overview = make_overview
extract_skills_auto = extract_keywords
