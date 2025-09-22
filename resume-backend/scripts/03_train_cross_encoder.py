# scripts/03_train_cross_encoder.py
import json, math
from pathlib import Path
from torch.utils.data import DataLoader
from sentence_transformers.cross_encoder import CrossEncoder
from sentence_transformers import InputExample

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT  = ROOT / "app" / "models" / "cross_encoder"

TRAIN = DATA / "train_pairs.jsonl"
VAL   = DATA / "val_pairs.jsonl"   # optional in this minimal script

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BATCH_SIZE = 8     # lower if you hit OOM
EPOCHS = 1         # start small, increase after pipeline is validated
LR = 2e-5          # default AdamW lr for CE

def load_pairs(path: Path):
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            # expects: {"text_a": "...", "text_b": "...", "label": 0.0/1.0}
            pairs.append(j)
    return pairs

def main():
    train_pairs = load_pairs(TRAIN)

    # Build InputExamples
    train_samples = [
        InputExample(texts=[p["text_a"], p["text_b"]], label=float(p["label"]))
        for p in train_pairs
    ]

    train_dl = DataLoader(train_samples, shuffle=True, batch_size=BATCH_SIZE)

    model = CrossEncoder(MODEL_NAME, num_labels=1)  # regression-style score
    warmup_steps = math.ceil(len(train_dl) * EPOCHS * 0.1)

    # ST 2.x and 3.x both support this signature:
    # - no evaluator (keeps things simple / avoids HF Trainer eval requirements)
    model.fit(
        train_dataloader=train_dl,
        epochs=EPOCHS,
        warmup_steps=warmup_steps,
        output_path=str(OUT),
        optimizer_params={"lr": LR},
        show_progress_bar=True,
    )

    print(f"Saved cross-encoder to {OUT}")

if __name__ == "__main__":
    main()
