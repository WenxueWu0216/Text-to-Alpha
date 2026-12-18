"""Metrics for the distillation report: agreement with a label set, calibration, and
paired bootstrap confidence intervals for differences between two methods' daily series."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from t2a.distill.dataset import CLASSES


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Top-label ECE: |accuracy - confidence| per equal-width confidence bin, weighted by bin size."""
    probs = np.asarray(probs, dtype=float)
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    correct = (pred == np.asarray(y_true)).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)  # conf == 1.0 goes in the top bin
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def agreement(y_true: list[str] | np.ndarray, y_pred: list[str] | np.ndarray | None = None,
              probs: np.ndarray | None = None) -> dict:
    """Accuracy, macro-F1 and Cohen's kappa of predictions vs a label set (classes = CLASSES).

    probs (n x 3, CLASSES order) also gives the predicted class (argmax) and the ECE;
    methods with no probabilities (the lexicon) pass y_pred and get ece = None.
    """
    idx = {c: i for i, c in enumerate(CLASSES)}
    yt = np.array([idx[y] for y in y_true])
    if probs is not None:
        yp = np.asarray(probs).argmax(axis=1)
    else:
        yp = np.array([idx[y] for y in y_pred])
    return {"n": int(len(yt)),
            "accuracy": float(accuracy_score(yt, yp)),
            "macro_f1": float(f1_score(yt, yp, average="macro", labels=[0, 1, 2], zero_division=0)),
            "cohen_kappa": float(cohen_kappa_score(yt, yp, labels=[0, 1, 2])),
            "ece": expected_calibration_error(probs, yt) if probs is not None else None,
            "pred_share": {c: float((yp == i).mean()) for c, i in idx.items()}}


def sign_class(score: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """Continuous score -> class by sign (lexicon). |score| <= eps -> neutral."""
    s = np.asarray(score, dtype=float)
    return np.where(s > eps, "positive", np.where(s < -eps, "negative", "neutral"))


def block_bootstrap_indices(n: int, n_boot: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Circular moving-block bootstrap: keeps short-range autocorrelation of daily series."""
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(n_boot, -1)[:, :n]


def paired_bootstrap_diff(daily: pd.DataFrame, a: str, b: str, stat: Callable[[np.ndarray], float],
                          n_boot: int = 2000, block: int = 5, seed: int = 0, alpha: float = 0.05) -> dict:
    """CI for stat(daily[a]) - stat(daily[b]), resampling the SAME days for both methods.

    daily: one row per day, rows where either is missing are dropped. Pairing matters: on a
    given day both signals face the same news flow and the same returns, so their
    difference is much less noisy than either on its own.
    """
    d = daily[[a, b]].dropna()
    x, y = d[a].to_numpy(), d[b].to_numpy()
    idx = block_bootstrap_indices(len(d), n_boot, block, np.random.default_rng(seed))
    diffs = np.array([stat(x[i]) - stat(y[i]) for i in idx])
    lo, hi = np.nanquantile(diffs, [alpha / 2, 1 - alpha / 2])
    point = stat(x) - stat(y)
    # share of bootstrap differences on the other side of zero (two-sided, rough)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"diff": float(point), "ci_low": float(lo), "ci_high": float(hi), "p_boot": float(min(1.0, p)),
            "n_days": int(len(d)), "n_boot": n_boot, "block_days": block}
