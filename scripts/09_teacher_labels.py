"""Distillation step 1: Claude teacher labels on ~5,000 TRAIN-split articles.

  python scripts/09_teacher_labels.py --estimate-only   # exact input tokens (free endpoint), no spend
  python scripts/09_teacher_labels.py --allow-api       # paid: submits one Message Batch
  python scripts/09_teacher_labels.py                   # cache only: rebuild parquet + report

The scorer is the one from 03_run_llm.py (same model, prompt version, masking, schema and
SQLite cache). Validation articles are never selected; the locked test split is never opened.

dev.parquet also holds every other eligible dev stock-day WITHOUT a teacher score (empty
teacher_score / teacher_label): the market-trained control and the dev IC only need returns.
"""
import argparse
import importlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from t2a.config import REPO_ROOT, load_config
from t2a.data.io import load_events, load_panel
from t2a.data.split import assign_distill_split
from t2a.eval.llm_analysis import status_summary
from t2a.eval.metrics import evaluate
from t2a.provenance import RESULTS_DIR, write_result
from t2a.signals.aggregate import to_stock_day
from t2a.signals.budget import BudgetExceeded, Ledger
from t2a.signals.llm import (
    MAX_TOKENS,
    PROMPT_VERSION,
    ClaudeScorer,
    Prices,
    build_system,
    build_user_message,
    cache_key,
    records_to_frame,
)
from t2a.signals.sampling import cap_per_stock_day, sample_days_per_month

run_llm = importlib.import_module("03_run_llm")  # reuse its masking, cost and budget helpers

PARTS = ("train", "dev")
METRICS = ["n_obs", "n_days", "ic_mean", "ic_std", "ic_tstat", "ic_hit_rate", "ls_sharpe_gross", "macro_f1"]


def select(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Articles the teacher scores, the remaining dev stock-days (market data only), counts."""
    D = cfg["distill"]
    events = load_events(cfg, splits=("train",))
    val = load_events(cfg, splits=("val",), columns=["news_id", "title_norm"])
    days = pd.DatetimeIndex(sorted(load_panel(cfg, splits=("train",), columns=["date"])["date"].unique()))
    events["part"] = assign_distill_split(events["trade_date"], days, D["student_train_end"],
                                          D["dev_end"], D["embargo_days"])

    # Recurring boilerplate headlines appear in several periods. Drop them from the earlier
    # part so no headline the student trains on reappears in dev or val.
    in_val = events["news_id"].isin(val["news_id"]) | events["title_norm"].isin(val["title_norm"])
    dev_titles = events.loc[events["part"] == "dev", "title_norm"]
    in_dev = (events["part"] == "train") & events["title_norm"].isin(dev_titles)
    pool = events[events["part"].isin(PARTS) & ~in_val & ~in_dev]

    n_months = events["trade_date"].dt.to_period("M").nunique()
    capped = cap_per_stock_day(pool, 1, D["seed"])
    sub = sample_days_per_month(capped, round(D["n_articles"] / n_months), D["seed"])
    sub = sub.sort_values(["trade_date", "ticker"]).reset_index(drop=True)

    unscored = capped[(capped["part"] == "dev") & ~capped["news_id"].isin(sub["news_id"])]

    both = pd.concat([sub, unscored])
    assert not both.duplicated(["trade_date", "ticker"]).any()
    assert set(both["split"]) == {"train"}
    assert not both["news_id"].isin(val["news_id"]).any()
    info = {"dropped_headline_also_in_val": int(in_val.sum()), "dropped_headline_also_in_dev": int(in_dev.sum()),
            "embargoed_articles": int((events["part"] == "embargo").sum())}
    return sub, unscored, info


def count_all_tokens(scorer: ClaudeScorer, system: str, messages: list[str]) -> int:
    """Exact input tokens of every message (count_tokens is free)."""
    chunks = [messages[i::8] for i in range(8)]
    with ThreadPoolExecutor(8) as ex:
        return sum(sum(c) for c in ex.map(lambda c: scorer.count_input_tokens(system, c), chunks))


def dist(s: pd.Series) -> dict:
    return {str(k): float(v) for k, v in s.value_counts(normalize=True).sort_index().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--allow-api", action="store_true", help="permit the paid batch")
    args = ap.parse_args()

    cfg = load_config()
    P, L, D = cfg["paths"], cfg["llm"], cfg["distill"]
    V = L["variants"]["teacher"]
    prices = Prices(L["prices_per_mtok"]["input"], L["prices_per_mtok"]["output"])
    ledger = Ledger(P["llm_ledger"])
    scorer = ClaudeScorer(L["model"], P["llm_cache"], L["max_concurrency"])

    sub, unscored, info = select(cfg)
    system = build_system()
    m_title, m_body = run_llm.masked(sub, "title", cfg), run_llm.masked(sub, "body", cfg)
    messages = [build_user_message(t, b) for t, b in zip(m_title, m_body)]
    keys = [cache_key(L["model"], system, m) for m in messages]
    msg_of = dict(zip(keys, messages))
    print(f"teacher ({L['model']}, prompt {PROMPT_VERSION}): {len(sub):,} articles, "
          f"{sub['trade_date'].nunique()} days, {sub['ticker'].nunique()} tickers; {info}")

    if args.allow_api and scorer._pending():
        print("collecting batches left over from an earlier run ...")
        scorer.collect_batches()
    cached = scorer.cache.get_many(list(msg_of))
    todo = [k for k in msg_of if k not in cached]
    print(f"cache: {len(msg_of) - len(todo):,} hits, {len(todo):,} to score")

    if todo:
        if not (args.estimate_only or args.allow_api):
            sys.exit("STOP: uncached articles. Pass --estimate-only (free) or --allow-api (paid).")
        n_in = count_all_tokens(scorer, system, [msg_of[k] for k in todo])
        out_tok = json.loads((RESULTS_DIR / "llm_zero_shot.json").read_text())["tokens"]["output_per_article"]
        est = prices.cost(n_in, out_tok * len(todo), batch=True)
        worst = prices.cost(n_in, MAX_TOKENS * len(todo), batch=True)
        print(f"estimate: {len(todo):,} batch calls, {n_in:,} input tokens (count_tokens on every request), "
              f"{out_tok:.1f} output tokens/call (measured on the val run)\n"
              f"          expected ${est:.2f}; bound if every reply hit max_tokens={MAX_TOKENS}: ${worst:.2f}")
        try:
            run_llm.gate("teacher", est, ledger, L, V)
        except BudgetExceeded as e:
            sys.exit(f"STOP: {e}. Nothing was sent to the paid API.")
        if args.estimate_only:
            return
        scorer.submit_batch(system, [(k, msg_of[k]) for k in todo])
        scorer.collect_batches()
        recs = list(scorer.cache.get_many(todo).values())
        ledger.record("teacher:batch", run_llm.spend_of(recs, prices), calls=len(recs),
                      prompt_version=PROMPT_VERSION)

    # ---- dataset + report ---------------------------------------------------------------
    cache = scorer.cache.get_many(list(msg_of))
    sub = sub.join(records_to_frame([cache.get(k) for k in keys]))
    validity = status_summary(sub)
    ok = sub[sub["status"] == "ok"].copy()
    ok["masked_headline"] = pd.Series(m_title, index=sub.index)
    unscored = unscored.assign(masked_headline=run_llm.masked(unscored, "title", cfg))
    ok = pd.concat([ok, unscored], ignore_index=True)
    # Control target: rank of excess_ret in the day's FULL universe, scaled to [-1, 1].
    panel = load_panel(cfg, splits=("train",))
    r = panel.groupby("date")["excess_ret"]
    panel["market_rank"] = 2 * (r.rank() - 1) / (r.transform("size") - 1) - 1
    ok = ok.merge(panel[["date", "ticker", "market_rank"]], left_on=["trade_date", "ticker"],
                  right_on=["date", "ticker"], how="left", validate="one_to_one")
    assert ok["market_rank"].notna().all()

    data = ok.rename(columns={"title": "headline", "llm_signal": "teacher_score",
                              "direction": "teacher_label", "label": "market_label"})
    cols = ["news_id", "date", "ticker", "headline", "masked_headline", "teacher_score", "teacher_label",
            "excess_ret", "market_rank", "market_label"]
    out_dir = REPO_ROOT / D["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = {}
    for p in PARTS:
        part = data[data["part"] == p].sort_values(["date", "ticker"])
        part[cols].to_parquet(out_dir / f"{p}.parquet", index=False)
        rows = {"n_rows": len(part), "n_rows_days": int(part["date"].nunique())}
        # everything below describes the teacher, so it covers the scored rows only
        part, ev = part[part["teacher_score"].notna()], ok[(ok["part"] == p) & ok["llm_signal"].notna()]
        m = evaluate(to_stock_day(ev, "llm_signal"), min_names=cfg["eval"]["min_names_per_day"],
                     cost_bps_per_side=cfg["eval"]["cost_bps_per_side"], top_q=cfg["labels"]["top_quantile"])
        parts[p] = {**rows, "n_teacher_scored": len(part), "days": int(part["date"].nunique()),
                    "first_day": str(part["date"].min().date()), "last_day": str(part["date"].max().date()),
                    "articles_per_month": {str(k): int(v) for k, v in
                                           part.groupby(part["date"].dt.to_period("M")).size().items()},
                    "teacher_label_share": dist(part["teacher_label"]),
                    "market_label_share": dist(part["market_label"]),
                    "teacher_score": part["teacher_score"].describe().to_dict(),
                    "teacher_eval": {k: m[k] for k in METRICS}}
    unique = list(cache.values())
    usd = run_llm.spend_of(unique, prices)
    payload = {"model": L["model"], "prompt_version": PROMPT_VERSION, "teacher_score": "direction x confidence",
               "selection": info, "validity": validity, "unique_requests": len(unique),
               "cost_usd": usd, "cost_usd_per_1k_articles": usd / len(sub) * 1000,
               "spend_usd_total_ledger": ledger.spent(), "parts": parts}
    print(json.dumps(payload, indent=1, default=float))
    print(f"saved {write_result('teacher_labels', payload, cfg)}")


if __name__ == "__main__":
    main()
