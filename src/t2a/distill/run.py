"""One student run end to end: train -> predict val + external sets -> write files.

Outputs (small, committed, no article text):
  <out_dir>/preds/<run>__val.csv          news_id, p_negative, p_neutral, p_positive, score
  <out_dir>/preds/<run>__<external>.csv   id, p_..., score
  <out_dir>/train_<run>.json              hyperparameters, params, wall clock, dev history,
                                          agreement numbers; git commit + config (t2a.provenance)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from t2a.distill.dataset import CLASSES, student_text
from t2a.distill.metrics import agreement
from t2a.distill.predict import predict_proba, prediction_frame
from t2a.distill.train import StudentSpec, pick_device, texts_of, train_student
from t2a.provenance import write_result

SERVING_TEMPLATE = student_text("{headline}", "")  # a bare headline, shaped like the training text


def run_name(student: str, weighting: str) -> str:
    return student + ("_confw" if weighting == "confidence" else "")


def predict_sets(model, tok, class_ids, spec_max_length: int, val: pd.DataFrame | None,
                 val_texts: list[str] | None, externals: dict[str, pd.DataFrame], ext_texts: dict[str, list[str]],
                 run: str, out_dir: Path, batch_size: int, device) -> dict:
    preds = out_dir / "preds"
    preds.mkdir(parents=True, exist_ok=True)
    res = {}
    t0 = time.perf_counter()
    if val is not None:
        p = predict_proba(model, tok, val_texts, class_ids, spec_max_length, batch_size, device)
        prediction_frame(val["news_id"], p, "news_id").to_csv(preds / f"{run}__val.csv", index=False,
                                                              float_format="%.6g")
        res["val_teacher_agreement"] = agreement(val["direction"].tolist(), probs=p)
    for name, df in externals.items():
        p = predict_proba(model, tok, ext_texts[name], class_ids, spec_max_length, batch_size, device)
        prediction_frame(df["id"], p).assign(label=df["label"].to_numpy()).to_csv(
            preds / f"{run}__{name}.csv", index=False, float_format="%.6g")  # human label kept for the report
        res[f"{name}_agreement"] = agreement(df["label"].tolist(), probs=p)
    res["predict_wall_clock_s"] = time.perf_counter() - t0
    return res


def run_student(spec: StudentSpec, fit: pd.DataFrame, dev: pd.DataFrame, val: pd.DataFrame,
                externals: dict[str, pd.DataFrame], cfg: dict, out_dir: Path, seed: int = 0,
                weighting: str = "none", max_steps: int | None = None, save_model_dir: Path | None = None,
                device=None, log=print) -> dict:
    run = run_name(spec.name, weighting)
    device = device or pick_device()
    model, tok, class_ids, info = train_student(spec, fit, dev, seed, weighting, device, max_steps, log)
    ext_texts = {n: [student_text(t, "") for t in d["text"]] for n, d in externals.items()}
    info.update(predict_sets(model, tok, class_ids, spec.max_length, val, texts_of(val), externals, ext_texts,
                             run, out_dir, spec.eval_batch_size, device))
    info.update(run=run, student=spec.name, input="student_text(title_masked, body_masked)",
                serving_template=SERVING_TEMPLATE)
    if save_model_dir is not None:
        d = save_model_dir / run
        model.save_pretrained(d)
        tok.save_pretrained(d)
        (d / "distill_meta.json").write_text(json.dumps({
            "run": run, "student": spec.name, "base_model": spec.model, "revision": spec.revision,
            "classes": list(CLASSES), "max_length": spec.max_length, "input_template": SERVING_TEMPLATE}, indent=2))
        info["saved_model"] = str(d)
    write_result(f"train_{run}", info, cfg, out_dir)
    a = info["val_teacher_agreement"]
    log(f"[{run}] val vs Claude: acc {a['accuracy']:.4f} macro-F1 {a['macro_f1']:.4f} "
        f"kappa {a['cohen_kappa']:.4f} ECE {a['ece']:.4f} | train {info['wall_clock_train_s']:.0f}s")
    return info


def run_finbert_baseline(cfg: dict, val_headlines: pd.DataFrame, externals: dict[str, pd.DataFrame],
                         out_dir: Path, device=None) -> dict:
    """Untrained ProsusAI/finbert, as benchmarked: raw (unmasked) headline, max_length 64.

    For axis 1 (agreement with Claude) and axis 2 (human labels). Its downstream val numbers
    come from the existing data/signals/finbert_events.parquet, not from here.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    fb = cfg["finbert"]
    rev = cfg["distill"]["students"]["finbert_ft"]["revision"]
    device = device or pick_device()
    tok = AutoTokenizer.from_pretrained(fb["model"], revision=rev)
    model = AutoModelForSequenceClassification.from_pretrained(fb["model"], revision=rev,
                                                               dtype=torch.float32).to(device).eval()
    label2id = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    class_ids = [label2id[c] for c in CLASSES]
    with torch.inference_mode():
        info = predict_sets(model, tok, class_ids, fb["max_length"], None, None, externals,
                            {n: d["text"].tolist() for n, d in externals.items()}, "finbert_base", out_dir,
                            fb["batch_size"], device)
        p = predict_proba(model, tok, val_headlines["title"].tolist(), class_ids, fb["max_length"],
                          fb["batch_size"], device)
    prediction_frame(val_headlines["news_id"], p, "news_id").to_csv(
        out_dir / "preds" / "finbert_base__val.csv", index=False, float_format="%.6g")
    info.update(run="finbert_base", model=fb["model"], revision=rev, input="raw headline, max_length 64")
    write_result("train_finbert_base", info, cfg, out_dir)
    return info


FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures"


def smoke(cfg: dict, out_dir: Path, max_steps: int = 2, log=print) -> dict[str, dict]:
    """Every student architecture, tiny and random, a few CPU steps on tests/fixtures.

    Checks the whole path (load, label mapping, LoRA wrap + merge, weighting, predict, save,
    provenance) without a GPU, a download or the real data.
    """
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    df = pd.read_csv(FIXTURES / "distill_tiny.csv")
    ext = {"tiny_external": pd.read_csv(FIXTURES / "distill_external_tiny.csv")}
    fit, dev, val = (df[df["distill_split"] == s] for s in ("fit", "dev", "val"))
    out = {}
    for i, (name, d) in enumerate(cfg["distill"]["smoke_students"].items()):
        weighting = "confidence" if i == 0 else "none"  # cover the ablation path too
        spec = StudentSpec.from_config(name, d)
        out[run_name(name, weighting)] = run_student(
            spec, fit, dev, val, ext, cfg, out_dir, seed=cfg["distill"]["seed"], weighting=weighting,
            max_steps=max_steps, save_model_dir=out_dir / "models", device=torch.device("cpu"), log=log)
    return out
