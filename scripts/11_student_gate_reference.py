"""Freeze the student's eval-gate reference: PyTorch fp32 scores on the fixture (before any ONNX export).

  python scripts/11_student_gate_reference.py   # service/eval_fixture/student_{gate.json,reference_scores.parquet}

Same fixture and tolerances as the FinBERT gate; only the reference differs.
"""
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from eval_gate import FIXTURE_DIR, fixture_metrics, fixture_texts
from t2a.config import load_config

students = importlib.import_module("10_score_students")


def main():
    import pandas as pd

    cfg = load_config()
    fx = pd.read_parquet(FIXTURE_DIR / "val_fixture.parquet")
    info = json.loads((students.MODELS / "run_info.json").read_text())
    src = students.MODELS / "teacher_merged"
    model = AutoModelForSequenceClassification.from_pretrained(src, dtype=torch.float32).eval()
    scores = students.predict(model, AutoTokenizer.from_pretrained(src),
                              fixture_texts(fx, {"input": "masked_headline"}, cfg), info["max_length"])
    fx[["news_id"]].assign(score=scores).to_parquet(FIXTURE_DIR / "student_reference_scores.parquet", index=False)

    base = json.loads((FIXTURE_DIR / "gate.json").read_text())
    ic = round(float(fixture_metrics(fx, scores, cfg)["ic_mean"]), 5)
    gate = {"served_model": None, "candidate": f"distilled student, seed {info['merged_seed']}, model.fp16w.onnx",
            "input": "masked_headline", "reference_ic": ic, "ic_margin": base["ic_margin"],
            "min_ic": round(ic - base["ic_margin"], 5), "reference_scores": "student_reference_scores.parquet",
            "min_score_spearman": base["min_score_spearman"],
            "max_mean_abs_score_diff": base["max_mean_abs_score_diff"],
            "rationale": "Same fixture and tolerances as gate.json. The reference is the PyTorch fp32 model, so the "
                         "gate tests the ONNX export and fp16 storage, not whether the student beats FinBERT."}
    (FIXTURE_DIR / "student_gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
