"""2-step CPU training of every student architecture (tiny random models) on tests/fixtures.

Needs torch + transformers + peft (installed in CI); skipped where they are missing.
"""
import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from t2a.config import load_config  # noqa: E402
from t2a.distill.dataset import CLASSES  # noqa: E402
from t2a.distill.train import class_ids_for  # noqa: E402


def test_finbert_label_order_is_read_from_config():
    finbert = {0: "positive", 1: "negative", 2: "neutral"}
    assert class_ids_for(finbert) == [1, 2, 0]  # CLASSES = negative, neutral, positive
    assert class_ids_for(dict(enumerate(CLASSES))) == [0, 1, 2]


@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory):
    from t2a.distill.run import smoke

    out = tmp_path_factory.mktemp("distill_smoke")
    return out, smoke(load_config(), out, max_steps=2, log=lambda *a: None)


def test_smoke_trains_every_student_and_writes_files(smoke_run):
    out, res = smoke_run
    assert set(res) == {"finbert_ft_confw", "deberta_v3_small", "qwen25_05b_lora"}
    val = pd.read_csv("tests/fixtures/distill_tiny.csv").query("distill_split == 'val'")
    for run, info in res.items():
        assert info["steps"] == 2
        preds = pd.read_csv(out / "preds" / f"{run}__val.csv")
        assert preds["news_id"].tolist() == val["news_id"].tolist()
        p = preds[[f"p_{c}" for c in CLASSES]].to_numpy()
        assert np.allclose(p.sum(axis=1), 1, atol=1e-5)
        assert np.allclose(preds["score"], p[:, 2] - p[:, 0], atol=1e-5)  # P(pos) - P(neg)
        assert (out / "preds" / f"{run}__tiny_external.csv").exists()
        meta = json.loads((out / f"train_{run}.json").read_text())
        assert meta["git_commit"] and meta["config"]["distill"] and meta["spec"]["lr"] > 0
        assert (out / "models" / run / "distill_meta.json").exists()


def test_lora_student_reports_adapter_and_is_merged(smoke_run):
    from transformers import AutoModelForSequenceClassification

    out, res = smoke_run
    info = res["qwen25_05b_lora"]
    assert info["lora"]["r"] == 4 and info["lora"]["target_modules"] == ["q_proj", "v_proj"]
    assert 0 < info["params_trainable"] < info["params_total"]
    m = AutoModelForSequenceClassification.from_pretrained(out / "models" / "qwen25_05b_lora")
    assert not any("lora" in n for n, _ in m.named_parameters())  # merged into the base weights


def test_confidence_weighting_ran(smoke_run):
    _, res = smoke_run
    assert res["finbert_ft_confw"]["weighting"] == "confidence"
