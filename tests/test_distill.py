import pandas as pd
import pytest

from t2a.data.split import assign_distill_split
from t2a.signals.sampling import sample_days_per_month

DAYS = pd.bdate_range("2021-09-01", "2021-12-31")


def test_distill_split_embargoes_five_trading_days():
    s = assign_distill_split(pd.Series(DAYS), DAYS, "2021-09-30", "2021-12-31", 5)
    by = pd.Series(DAYS).groupby(s).agg(["min", "max", "size"])
    assert by.loc["train", "max"] == pd.Timestamp("2021-09-30")
    assert by.loc["embargo", "size"] == 5
    assert by.loc["dev", "min"] == pd.Timestamp("2021-10-08")
    assert set(by.index) == {"train", "embargo", "dev"}


def test_distill_split_rejects_val_dates():
    with pytest.raises(ValueError):
        assign_distill_split(pd.Series(pd.to_datetime(["2022-01-10"])), DAYS, "2021-09-30", "2021-12-31", 5)


def test_monthly_sampling_is_even_whole_days_and_deterministic():
    ev = pd.DataFrame([{"trade_date": d, "ticker": f"T{i}"} for d in DAYS for i in range(20 + d.month)])
    out = sample_days_per_month(ev, 100, seed=0)
    per_month = out.groupby(out["trade_date"].dt.month).size()
    assert set(per_month.index) == {9, 10, 11, 12} and per_month.between(80, 120).all()
    full = ev.groupby("trade_date").size()
    assert (out.groupby("trade_date").size() == full.reindex(out["trade_date"].unique())).all()
    pd.testing.assert_frame_equal(out, sample_days_per_month(ev, 100, seed=0))
