"""The student gate and results rows that CI can check without the (git-ignored) student weights."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

from eval_gate import FIXTURE_DIR, fixture_metrics, fixture_texts
from t2a.config import load_config


def test_student_gate_reference_matches_the_fixture():
    cfg = load_config()
    gate = json.loads((FIXTURE_DIR / "student_gate.json").read_text())
    fx = pd.read_parquet(FIXTURE_DIR / "val_fixture.parquet")
    ref = pd.read_parquet(FIXTURE_DIR / gate["reference_scores"])
    assert ref["news_id"].tolist() == fx["news_id"].tolist() and ref["score"].notna().all()
    assert abs(fixture_metrics(fx, ref["score"].to_numpy(), cfg)["ic_mean"] - gate["reference_ic"]) < 1e-4


def test_only_the_student_gate_masks_company_names():
    cfg = load_config()
    fx = pd.DataFrame({"title": ["Apple beats estimates"], "ticker": ["AAPL"]})
    assert fixture_texts(fx, json.loads((FIXTURE_DIR / "gate.json").read_text()), cfg) == ["Apple beats estimates"]
    assert "Apple" not in fixture_texts(fx, json.loads((FIXTURE_DIR / "student_gate.json").read_text()), cfg)[0]
