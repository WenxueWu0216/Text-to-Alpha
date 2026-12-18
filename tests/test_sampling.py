import pandas as pd

from t2a.signals.sampling import cap_per_stock_day


def _events():
    rows = []
    # AAPL/2021-01-01 has 5 items (> k), MSFT/2021-01-01 has 2 items (<= k)
    for i in range(5):
        rows.append({"trade_date": "2021-01-01", "ticker": "AAPL", "news_id": f"a{i}"})
    for i in range(2):
        rows.append({"trade_date": "2021-01-01", "ticker": "MSFT", "news_id": f"m{i}"})
    return pd.DataFrame(rows)


def test_no_group_exceeds_k():
    out = cap_per_stock_day(_events(), k=2, seed=0)
    counts = out.groupby(["trade_date", "ticker"]).size()
    assert (counts <= 2).all()


def test_small_groups_kept_whole():
    out = cap_per_stock_day(_events(), k=2, seed=0)
    msft = out[out["ticker"] == "MSFT"]
    assert len(msft) == 2
    assert set(msft["news_id"]) == {"m0", "m1"}


def test_deterministic_for_fixed_seed():
    events = _events()
    out1 = cap_per_stock_day(events, k=2, seed=0)
    out2 = cap_per_stock_day(events, k=2, seed=0)
    pd.testing.assert_frame_equal(
        out1.sort_values("news_id").reset_index(drop=True),
        out2.sort_values("news_id").reset_index(drop=True),
    )


def _train_events(seed=0):
    import numpy as np

    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-01-01", "2021-12-31")
    n = 3000
    return pd.DataFrame({"trade_date": rng.choice(days, n),
                         "ticker": rng.choice(["AAPL", "MSFT", "JPM", "XOM"], n, p=[0.4, 0.3, 0.2, 0.1]),
                         "news_id": [f"n{i}" for i in range(n)]})


def test_stratified_sample_exact_size_and_proportional():
    from t2a.signals.sampling import stratified_sample

    ev = _train_events()
    out = stratified_sample(ev, 600, seed=0)
    assert len(out) == 600 and out["news_id"].is_unique
    cell = lambda d: pd.to_datetime(d["trade_date"]).dt.strftime("%Y-%m") + "|" + d["ticker"]
    want = cell(ev).value_counts() * 600 / len(ev)
    got = cell(out).value_counts().reindex(want.index, fill_value=0)
    assert ((got - want).abs() < 1).all()  # floor or ceil of the proportional share


def test_stratified_sample_deterministic_and_passthrough():
    from t2a.signals.sampling import stratified_sample

    ev = _train_events()
    a = stratified_sample(ev, 500, seed=3)["news_id"].sort_values().tolist()
    b = stratified_sample(ev, 500, seed=3)["news_id"].sort_values().tolist()
    assert a == b
    assert stratified_sample(ev, None, seed=0) is ev
    assert len(stratified_sample(ev, 10_000, seed=0)) == len(ev)
