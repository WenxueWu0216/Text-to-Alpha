"""Report functions on synthetic val data (no real data, no models)."""
import numpy as np
import pandas as pd
import pytest

from t2a.distill.report import PROB_COLS, downstream, human_agreement, markdown, teacher_agreement

CFG = {"eval": {"min_names_per_day": 5, "cost_bps_per_side": 5, "cost_grid_bps_per_side": [0, 5]},
       "labels": {"horizon_days": 1, "top_quantile": 0.3}}


def _probs(rng, n):
    p = rng.dirichlet([1, 1, 1], n)
    return pd.DataFrame(p, columns=PROB_COLS)


def _sub(n_days=60, n_names=12, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2022-01-03", periods=n_days)
    df = pd.DataFrame([(d, f"T{i}") for d in days for i in range(n_names)], columns=["trade_date", "ticker"])
    df["news_id"] = [f"n{i}" for i in range(len(df))]
    df["excess_ret"] = rng.normal(0, 0.01, len(df))
    df["fwd_ret"] = df["excess_ret"] + 0.001
    df["label"] = np.sign(df["excess_ret"]).astype(int)
    df["split"] = "val"
    df["good"] = df["excess_ret"] + rng.normal(0, 0.01, len(df))   # informative signal
    df["noise"] = rng.normal(0, 1, len(df))                         # pure noise
    df["noise2"] = rng.normal(0, 1, len(df))
    return df


def test_downstream_ranks_an_informative_signal_above_noise():
    sub = _sub()
    out = downstream(sub, {"llm_zero_shot": "noise", "student": "good", "other": "noise2"}, CFG,
                     boot={"n_boot": 300, "block_days": 5, "seed": 0})
    assert out["metrics"]["student"]["ic_mean"] > 0.3
    d = out["diff_vs"]["llm_zero_shot"]["student"]["ic_mean"]
    assert d["ci_low"] > 0 and d["n_days"] == 60
    assert "llm_zero_shot" not in out["diff_vs"]["llm_zero_shot"]
    with pytest.raises(ValueError):
        downstream(sub.assign(good=np.nan), {"llm_zero_shot": "noise", "student": "good"}, CFG)


def test_teacher_and_human_agreement_and_markdown():
    rng = np.random.default_rng(1)
    tv = pd.DataFrame({"news_id": [f"n{i}" for i in range(50)],
                       "direction": rng.choice(["negative", "neutral", "positive"], 50)})
    preds = {"student": pd.concat([tv[["news_id"]], _probs(rng, 50)], axis=1)}
    lex = pd.DataFrame({"news_id": tv["news_id"], "lexicon": rng.normal(size=50)})
    a1 = teacher_agreement(tv, preds, lex)
    assert set(a1) == {"student", "lexicon"} and a1["lexicon"]["ece"] is None
    with pytest.raises(ValueError):
        teacher_agreement(tv, {"student": preds["student"].head(10)})
    ext = {"phrasebank": {r: pd.concat([pd.DataFrame({"id": range(20), "label": ["neutral"] * 20}), _probs(rng, 20)],
                                       axis=1) for r in ("finbert_base", "student")}}
    a2 = human_agreement(ext, {"phrasebank": ["finbert_base"]})
    assert a2["phrasebank"]["finbert_base"]["trained_on_this_data"]
    assert not a2["phrasebank"]["student"]["trained_on_this_data"]
    a3 = downstream(_sub(), {"llm_zero_shot": "noise", "student": "good"}, CFG,
                    boot={"n_boot": 100, "block_days": 5, "seed": 0})
    md = markdown({"teacher_agreement": a1, "human_agreement": a2, "downstream": a3}, {"student": "S"})
    assert "| S |" in md and "† trained on this data" in md and "IC - Claude [95% CI]" in md
    assert "finbert_base | " in md and "† |" in md  # the flag lands on FinBERT's PhraseBank cell
