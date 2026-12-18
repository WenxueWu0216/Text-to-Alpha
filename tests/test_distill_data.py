"""Distillation data rules: masking, no test dates, fit/dev split."""
import re

import pandas as pd
import pytest

from t2a.distill.dataset import assign_distill_split, check_no_test_dates, masked_columns, student_text

CFG = {"llm": {"mask_entities": True}, "split": {"val_end": "2022-12-31"},
       "aliases": {"AAPL": ["Apple"], "JPM": ["JPMorgan", "JP Morgan"], "C": ["Citigroup", "Citi"]}}


def test_student_inputs_are_masked_like_the_teacher():
    df = pd.DataFrame({"ticker": ["AAPL", "JPM", "C"],
                       "title": ["Apple (AAPL) beats estimates", "JP Morgan raises dividend", "Citi cuts jobs"],
                       "body": ["Apple Inc said AAPL shares rose.", None, "Citigroup's CEO said C ..."]})
    out = masked_columns(df, CFG)
    for t, b, (_, row) in zip(out["title_masked"], out["body_masked"], df.iterrows()):
        text = student_text(t, b)
        assert "the Company" in text
        for name in CFG["aliases"][row["ticker"]] + [row["ticker"]]:
            # same word-boundary rule as mask_entities: "C" inside "CEO" is not the ticker
            assert not re.search(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", text.replace("the Company", ""))
    assert student_text(out["title_masked"][1], out["body_masked"][1]).endswith("(not available)")


def test_masking_is_required():
    with pytest.raises(ValueError):
        masked_columns(pd.DataFrame({"ticker": [], "title": [], "body": []}),
                       {**CFG, "llm": {"mask_entities": False}})


def test_test_dates_are_rejected():
    ok = pd.DataFrame({"trade_date": pd.to_datetime(["2021-06-01", "2022-12-30"])})
    check_no_test_dates(ok, CFG)
    with pytest.raises(ValueError):
        check_no_test_dates(pd.DataFrame({"trade_date": pd.to_datetime(["2023-01-09"])}), CFG)
    with pytest.raises(ValueError):
        check_no_test_dates(ok.assign(split=["train", "test"]), CFG)


def test_dev_is_last_tenth_after_embargo():
    days = pd.bdate_range("2021-01-01", periods=100)
    s = assign_distill_split(pd.Series(days), days, dev_frac=0.1, embargo=5)
    assert (s.iloc[-10:] == "dev").all() and (s.iloc[-15:-10] == "embargo").all()
    assert (s.iloc[:85] == "fit").all()


def test_teacher_val_uses_only_ok_val_rows_and_bundle_drops_identity():
    from t2a.distill.dataset import build_teacher_val, bundle_frame

    ev = pd.DataFrame({"news_id": ["a", "b", "c"], "trade_date": pd.to_datetime(["2022-03-01"] * 3),
                       "ticker": ["AAPL", "JPM", "C"], "title": ["Apple up", "JPMorgan down", "Citi flat"],
                       "body": ["", "", ""], "split": "val", "excess_ret": [0.01, -0.02, 0.0]})
    llm = pd.DataFrame({"news_id": ["a", "b", "c"], "status": ["ok", "ok", "invalid"],
                        "direction": ["positive", "negative", None], "confidence": [0.7, 0.8, None]})
    val = build_teacher_val(llm, ev, CFG)
    assert val["news_id"].tolist() == ["a", "b"]
    assert not {"ticker", "excess_ret", "label"} & set(bundle_frame(val, CFG).columns)
    with pytest.raises(ValueError):
        build_teacher_val(llm, ev.assign(split="test"), CFG)
