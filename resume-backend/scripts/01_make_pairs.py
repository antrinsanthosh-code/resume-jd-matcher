# scripts/01_make_pairs.py
import argparse, json
from pathlib import Path
import pandas as pd
from sentence_transformers import SentenceTransformer, util
import torch

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PAIR_OUT = DATA_DIR / "train_pairs.jsonl"
VAL_OUT  = DATA_DIR / "val_pairs.jsonl"

DEFAULT_EMBED = "all-MiniLM-L6-v2"

RESUME_HINTS = {"resume", "cv", "candidate", "profile", "summary", "experience", "skills"}
JD_HINTS     = {"jd", "job", "description", "role", "responsibilities", "requirements", "posting"}

def pick_text_col(df: pd.DataFrame, hints: set[str]) -> str | None:
    def avglen(col):
        try:
            s = df[col].astype(str)
            return int(s.str.len().fillna(0).mean())
        except Exception:
            return -1
    ranked = []
    for c in df.columns:
        name = str(c).lower()
        score = sum(1 for h in hints if h in name)
        ranked.append((c, score, avglen(c)))
    if not ranked:
        return None
    ranked.sort(key=lambda x: (x[1], x[2]), reverse=True)
    return ranked[0][0]

def read_texts(csv_path: Path, explicit_col: str | None, hints: set[str]) -> list[str]:
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    df = pd.read_csv(csv_path, encoding="utf-8", engine="python")
    if explicit_col:
        if explicit_col not in df.columns:
            raise KeyError(f"Column '{explicit_col}' not found in {csv_path.name}. Columns: {list(df.columns)}")
        col = explicit_col
    else:
        col = pick_text_col(df, hints)
        if col is None:
            raise RuntimeError(f"No suitable text column auto-detected in {csv_path.name}. Please pass --resume-col / --jd-col.")
    s = df[col].astype(str).fillna("").str.strip()
    s = s[s.str.len() > 50]  # keep non-trivial text rows
    return s.tolist()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume-csv", default=str(DATA_DIR / "clean_resume_data.csv"))
    ap.add_argument("--jd-csv",      default=str(DATA_DIR / "emed_careers_eu.csv"))
    ap.add_argument("--resume-col",  default=None, help="exact column name for resume text (e.g., Feature)")
    ap.add_argument("--jd-col",      default=None, help="exact column name for JD text (e.g., job_description)")
    ap.add_argument("--positives",   type=int, default=1, help="top-k positives per resume (default 1)")
    ap.add_argument("--negatives",   type=int, default=3, help="# negatives per positive (default 3)")
    ap.add_argument("--model",       default=DEFAULT_EMBED, help="SBERT model for weak labeling")
    args = ap.parse_args()

    resumes = read_texts(Path(args.resume_csv), args.resume_col, RESUME_HINTS)
    jobs    = read_texts(Path(args.jd_csv),     args.jd_col,     JD_HINTS)

    if not resumes or not jobs:
        raise SystemExit("No usable text found. Check column names and file paths.")

    print(f"Resumes: {len(resumes)} | Jobs: {len(jobs)}")
    print("Encoding with:", args.model)
    embed = SentenceTransformer(args.model)

    r_emb = embed.encode(resumes, convert_to_tensor=True, normalize_embeddings=True)
    j_emb = embed.encode(jobs,    convert_to_tensor=True, normalize_embeddings=True)

    sims = util.cos_sim(r_emb, j_emb)  # [R x J]
    pairs = []

    # top-k positives per resume
    k = min(max(1, args.positives), sims.shape[1])
    values, indices = torch.topk(sims, k=k, dim=1)

    for i in range(len(resumes)):
        pos_idxs = set(map(int, indices[i].tolist()))
        # add positives
        for j_idx in pos_idxs:
            pairs.append({"text_a": resumes[i], "text_b": jobs[j_idx], "label": 1.0})
        # add negatives by spaced offsets
        step = max(1, len(jobs) // (args.negatives + 1))
        added = 0
        cur = (next(iter(pos_idxs)) + step) % len(jobs)
        while added < args.negatives:
            if cur not in pos_idxs:
                pairs.append({"text_a": resumes[i], "text_b": jobs[cur], "label": 0.0})
                added += 1
            cur = (cur + step) % len(jobs)

    # 90/10 split
    cut = int(len(pairs) * 0.9)
    PAIR_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(PAIR_OUT, "w", encoding="utf-8") as f:
        for p in pairs[:cut]:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(VAL_OUT, "w", encoding="utf-8") as f:
        for p in pairs[cut:]:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"Wrote {PAIR_OUT} and {VAL_OUT} | total pairs: {len(pairs)}")

if __name__ == "__main__":
    main()
