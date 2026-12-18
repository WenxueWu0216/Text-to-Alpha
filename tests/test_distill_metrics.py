"""Distillation report metrics and external-set label mappings on toy inputs."""
import numpy as np
import pandas as pd
import pytest

from t2a.distill.external import TWITTER_LABELS, clean_tweet, parse_phrasebank, parse_twitter
from t2a.distill.metrics import (
    agreement,
    block_bootstrap_indices,
    expected_calibration_error,
    paired_bootstrap_diff,
    sign_class,
)


def test_phrasebank_parsing_and_labels():
    lines = ["Profit rose 5 % .@positive", "", "Sales fell sharply .@negative",
             "The meeting is on Monday @ 10 am .@neutral"]  # '@' inside the sentence
    df = parse_phrasebank(lines)
    assert df["label"].tolist() == ["positive", "negative", "neutral"]
    assert df["text"].iloc[2] == "The meeting is on Monday @ 10 am ."


def test_twitter_label_mapping_follows_dataset_card():
    assert TWITTER_LABELS == {0: "negative", 1: "positive", 2: "neutral"}  # Bearish, Bullish, Neutral
    df = parse_twitter(pd.DataFrame({"text": ["$ALLY - Ally pulls outlook https://t.co/x", "b", "c"],
                                     "label": [0, 1, 2]}))
    assert df["label"].tolist() == ["negative", "positive", "neutral"]
    with pytest.raises(ValueError):
        parse_twitter(pd.DataFrame({"text": ["x"], "label": [3]}))


def test_clean_tweet_masks_cashtags_and_urls():
    assert clean_tweet("$DELL $HPE - Dell, HPE targets trimmed https://t.co/YRU") == \
        "the Company the Company - Dell, HPE targets trimmed"
    assert clean_tweet("$BRK.B: upgrade to Buy") == "the Company: upgrade to Buy"
    assert clean_tweet("costs $5 more") == "costs $5 more"  # amounts are not cashtags


def test_agreement_on_toy_labels():
    y = ["negative", "neutral", "positive", "positive"]
    perfect = agreement(y, y_pred=y)
    assert perfect["accuracy"] == perfect["macro_f1"] == perfect["cohen_kappa"] == 1.0
    assert perfect["ece"] is None
    probs = np.array([[.8, .1, .1], [.1, .8, .1], [.1, .1, .8], [.6, .2, .2]])  # last one wrong
    m = agreement(y, probs=probs)
    assert m["accuracy"] == 0.75
    assert m["pred_share"] == {"negative": 0.5, "neutral": 0.25, "positive": 0.25}
    assert -1 <= m["cohen_kappa"] < 1


def test_ece_known_values():
    y = np.array([0, 0, 0, 0])
    assert expected_calibration_error(np.tile([1.0, 0, 0], (4, 1)), y) == 0.0           # sure and right
    assert expected_calibration_error(np.tile([0.0, 1, 0], (4, 1)), y) == pytest.approx(1.0)  # sure and wrong
    # 70% confident, right 3 of 4 times -> |0.75 - 0.7| = 0.05
    p = np.tile([0.7, 0.2, 0.1], (4, 1))
    p[3] = [0.1, 0.7, 0.2]
    assert expected_calibration_error(p, y) == pytest.approx(0.05)


def test_sign_class():
    assert sign_class(np.array([0.2, 0.0, -1.0])).tolist() == ["positive", "neutral", "negative"]


def test_block_bootstrap_shapes():
    idx = block_bootstrap_indices(10, 7, 3, np.random.default_rng(0))
    assert idx.shape == (7, 10) and idx.min() >= 0 and idx.max() < 10


def test_paired_bootstrap_diff_detects_a_clear_gap_and_not_a_null():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.2, 400)
    daily = pd.DataFrame({"a": base + 0.05, "b": base + rng.normal(0, 0.01, 400), "c": base})
    gap = paired_bootstrap_diff(daily, "a", "b", np.mean, n_boot=500)
    assert gap["ci_low"] > 0 and gap["diff"] == pytest.approx(0.05, abs=0.01)
    null = paired_bootstrap_diff(daily, "c", "b", np.mean, n_boot=500)
    assert null["ci_low"] < 0 < null["ci_high"]
