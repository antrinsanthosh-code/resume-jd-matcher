# scripts/02_train_bi_encoder.py
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT  = ROOT / "app" / "models" / "bi_encoder"

TRAIN = DATA / "train_pairs.jsonl"
VAL   = DATA / "val_pairs.jsonl"  # optional (unused in this minimal script)

MODEL_NAME = "all-MiniLM-L6-v2"  # base; fine-tune on your pairs
BATCH_SIZE = 8                   # reduce if you get OOM
EPOCHS = 1                       # start small; increase after pipeline works

def load_pairs(path: Path):
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            # expect keys: text_a, text_b, label (0.0 or 1.0)
            pairs.append(j)
    return pairs

def main():
    train_pairs = load_pairs(TRAIN)

    # Convert to InputExample list
    train_samples = [
        InputExample(texts=[p["text_a"], p["text_b"]], label=float(p["label"]))
        for p in train_pairs
    ]

    # Build model and loss
    model = SentenceTransformer(MODEL_NAME)
    train_dl = DataLoader(train_samples, shuffle=True, batch_size=BATCH_SIZE)
    loss_fn = losses.CosineSimilarityLoss(model)

    # Warmup steps: ~10% of steps per epoch
    warmup_steps = int(len(train_dl) * EPOCHS * 0.1)

    # IMPORTANT (v3.x): do NOT pass evaluator/evaluation_steps/save_best_model here.
    # That would trigger HF Trainer's eval logic and require an eval_dataset.
    model.fit(
        train_objectives=[(train_dl, loss_fn)],
        epochs=EPOCHS,
        warmup_steps=warmup_steps,
        output_path=str(OUT),
        show_progress_bar=True,   # nice to have
    )

    print(f"Saved bi-encoder to {OUT}")

if __name__ == "__main__":
    main()
