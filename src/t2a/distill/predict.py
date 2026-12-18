"""Student inference: probabilities in CLASSES order and the evaluator's signal.

score = P(positive) - P(negative), the same definition as the FinBERT service.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from t2a.distill.dataset import CLASSES

POS, NEG = CLASSES.index("positive"), CLASSES.index("negative")


def encode(tok, texts: list[str], max_length: int, device):
    enc = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items() if k in tok.model_input_names}


def predict_proba(model, tok, texts: list[str], class_ids: list[int], max_length: int,
                  batch_size: int = 64, device=None) -> np.ndarray:
    """(n, 3) probabilities in CLASSES order, rows in input order. Length-sorted batches."""
    import torch

    device = device or next(model.parameters()).device
    model.eval()
    order = np.argsort([len(t) for t in texts], kind="stable")
    out = np.empty((len(texts), len(CLASSES)), dtype=np.float64)
    use_amp = torch.device(device).type == "cuda"
    with torch.inference_mode():
        for s in range(0, len(texts), batch_size):
            idx = order[s:s + batch_size]
            enc = encode(tok, [texts[i] for i in idx], max_length, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1)[:, class_ids]  # model label order -> CLASSES order
            out[idx] = probs.cpu().numpy()
    return out


def signal(probs: np.ndarray) -> np.ndarray:
    return probs[:, POS] - probs[:, NEG]


def prediction_frame(ids, probs: np.ndarray, id_col: str = "id") -> pd.DataFrame:
    df = pd.DataFrame({id_col: list(ids)})
    for i, c in enumerate(CLASSES):
        df[f"p_{c}"] = probs[:, i]
    df["score"] = signal(probs)
    return df


def read_predictions(path) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(path)
    return df, df[[f"p_{c}" for c in CLASSES]].to_numpy()
