"""Teacher-label datasets for the distilled students.

Three rules every distillation file obeys:
  1. Student inputs are the teacher's exact input: masked headline + masked lead, cut to the
     same BODY_CHARS and formatted by the same build_user_message. Students never see the
     company name or ticker, so they cannot learn ticker identity.
  2. No date after split.val_end is ever written (check_no_test_dates), whatever the caller passes.
  3. The distillation dev set (early stopping) is the last dev_frac of train trading days,
     separated from the fitting days by an embargo, like the main train/val split.
"""
from __future__ import annotations

import math

import pandas as pd

from t2a.data.news import mask_entities
from t2a.signals.llm import BODY_CHARS, DIRECTIONS, build_user_message

CLASSES = ("negative", "neutral", "positive")  # student class order; score = P(pos) - P(neg)
LABEL2ID = {c: i for i, c in enumerate(CLASSES)}
assert set(CLASSES) == set(DIRECTIONS)


def masked_columns(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """title_masked / body_masked exactly as the teacher prompt saw them."""
    if not cfg["llm"]["mask_entities"]:
        raise ValueError("distillation requires llm.mask_entities: true (students must not see identity)")
    al = cfg["aliases"]
    title = [mask_entities(t, k, al[k]) for t, k in zip(df["title"], df["ticker"])]
    body = [mask_entities(b or "", k, al[k])[:BODY_CHARS] for b, k in zip(df["body"].fillna(""), df["ticker"])]
    return df.assign(title_masked=title, body_masked=body)


def student_text(title_masked: str, body_masked: str) -> str:
    """The student's input string: identical to the teacher's user message."""
    return build_user_message(title_masked, body_masked)


def check_no_test_dates(df: pd.DataFrame, cfg: dict, col: str = "trade_date") -> None:
    last = pd.to_datetime(df[col]).max() if len(df) else None
    if last is not None and last > pd.Timestamp(cfg["split"]["val_end"]):
        raise ValueError(f"distillation data contains {col} {last.date()} after split.val_end "
                         f"{cfg['split']['val_end']}: the test split must not be used")
    if "split" in df and df["split"].isin(["test", "embargo"]).any():
        raise ValueError("distillation data contains rows outside train/val")


def assign_distill_split(dates: pd.Series, train_days, dev_frac: float = 0.1, embargo: int = 5) -> pd.Series:
    """fit / embargo / dev, on TRADING days of the train split.

    dev = the last ceil(dev_frac * n_days) train trading days; the `embargo` trading days
    before it are dropped, so no fitting label sits right next to an early-stopping label.
    """
    days = pd.DatetimeIndex(sorted(pd.to_datetime(pd.Series(train_days)).unique()))
    n_dev = max(1, math.ceil(len(days) * dev_frac))
    if n_dev + embargo >= len(days):
        raise ValueError("not enough train days for a dev set plus embargo")
    dev_start, fit_end = days[-n_dev], days[-n_dev - embargo - 1]
    d = pd.to_datetime(dates)
    out = pd.Series("embargo", index=dates.index)
    out[d <= fit_end] = "fit"
    out[d >= dev_start] = "dev"
    return out


TEACHER_COLUMNS = ["news_id", "trade_date", "title_masked", "body_masked", "direction", "confidence"]


def build_teacher_val(llm_events: pd.DataFrame, val_events: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Val teacher labels = the existing Claude zero-shot outputs (status ok), no new API calls.

    These are the same articles scripts/07_same_subset_table.py evaluates, so the students'
    downstream numbers sit on exactly the same rows as Claude, FinBERT and the lexicon.
    """
    if set(val_events["split"]) != {"val"}:
        raise ValueError("val teacher labels must come from the val split only")
    ok = llm_events.loc[llm_events["status"] == "ok", ["news_id", "direction", "confidence"]]
    df = val_events.merge(ok, on="news_id", how="inner")
    df = masked_columns(df, cfg).assign(distill_split="val")
    check_no_test_dates(df, cfg)
    return df[[*TEACHER_COLUMNS, "distill_split"]].reset_index(drop=True)


def bundle_frame(teacher: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """What leaves the local machine (e.g. to Colab): masked text + teacher labels only.

    No ticker, no returns, no realised labels: a GPU notebook needs nothing else, and
    nothing in it identifies the company or the outcome.
    """
    check_no_test_dates(teacher, cfg)
    ok = teacher[teacher.get("status", pd.Series("ok", index=teacher.index)) == "ok"]
    return ok[[*TEACHER_COLUMNS, "distill_split"]].reset_index(drop=True)
