"""Score the 6,365 same-subset val articles with the distilled students (local, free).

Input: models/distill_models/ (unzipped output of notebooks/distill_colab.ipynb).
Each adapter must first reproduce the dev predictions saved on Colab, so a tokenizer or
library version difference can't silently change the val scores.

  python scripts/10_score_students.py     # writes data/signals/student_events.parquet
"""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import json

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from t2a.config import load_config
from t2a.data.io import load_events

masked = importlib.import_module("03_run_llm").masked  # the masking used for the teacher and for training
MODELS = ROOT / "models" / "distill_models"
DEV_TOL = 1e-2  # T4 vs this machine; teacher scores span [-1, 1]


@torch.inference_mode()
def predict(model, tok, texts: list[str], max_length: int, batch_size: int = 32) -> np.ndarray:
    order = np.argsort([len(t) for t in texts])
    out = np.empty(len(texts), dtype=np.float32)
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        enc = tok([texts[j] for j in idx], truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        out[idx] = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits[:, 0].numpy()
    return out


def main():
    cfg = load_config()
    sig = cfg["paths"]["signals_dir"]
    info = json.loads((MODELS / "run_info.json").read_text())
    llm = pd.read_parquet(sig / "llm_zero_shot_events.parquet", columns=["news_id", "status"])
    val = load_events(cfg, splits=("val",), columns=["news_id", "trade_date", "ticker", "title"])
    val = val[val["news_id"].isin(llm.loc[llm["status"] == "ok", "news_id"])].reset_index(drop=True)
    val["masked_headline"] = masked(val, "title", cfg)

    dev = pd.read_parquet(cfg["paths"]["signals_dir"].parent / "distill" / "dev.parquet")
    saved = pd.read_parquet(MODELS / "dev_predictions.parquet").set_index("news_id").loc[dev["news_id"]]
    # teacher_merged ships the tokenizer used in training
    tok = AutoTokenizer.from_pretrained(MODELS / "teacher_merged")

    out = val[["news_id", "masked_headline"]].copy()
    for student in info["students"]:
        for seed in info["seeds"]:
            name = f"{student}_seed{seed}"
            base = AutoModelForSequenceClassification.from_pretrained(
                info["base_model"], num_labels=1, problem_type="regression", dtype=torch.float32)
            model = PeftModel.from_pretrained(base, MODELS / student / f"seed{seed}").eval()
            gap = np.abs(predict(model, tok, dev["masked_headline"].tolist(), info["max_length"])
                         - saved[name].to_numpy()).max()
            print(f"{name}: max dev difference vs Colab {gap:.2e}", flush=True)
            assert gap < DEV_TOL, f"{name} does not reproduce its Colab dev predictions"
            out[name] = predict(model, tok, out["masked_headline"].tolist(), info["max_length"])
    assert out.notna().all().all() and out["news_id"].is_unique
    out.to_parquet(sig / "student_events.parquet", index=False)
    print(f"{len(out):,} val articles -> {sig / 'student_events.parquet'}")


if __name__ == "__main__":
    main()
