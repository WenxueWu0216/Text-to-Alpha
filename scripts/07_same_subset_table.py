"""Compare Claude zero-shot, FinBERT, the LM lexicon and the distilled students on the SAME val articles.

Uses cached signals only (no API calls, no model inference):
  data/signals/llm_zero_shot_events.parquet   (Claude zero-shot, 1 article per stock-day)
  data/signals/finbert_events.parquet
  data/signals/lexicon_events.parquet
  data/signals/student_events.parquet         (2 students x 3 seeds, scripts/10_score_students.py)

  python scripts/07_same_subset_table.py      # writes results/val_same_subset.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from t2a.config import load_config
from t2a.data.io import load_events
from t2a.eval.metrics import daily_ic, ic_summary
from t2a.eval.report import evaluate_splits
from t2a.provenance import write_result
from t2a.signals.aggregate import to_stock_day

SPLIT = "val"
METHODS = [  # (result key, display name, score column, cached parquet)
    ("llm_zero_shot", "Claude zero-shot (direction x confidence)", "llm_signal", "llm_zero_shot_events.parquet"),
    ("finbert", "FinBERT (headline)", "finbert", "finbert_events.parquet"),
    ("lexicon_lm", "Loughran-McDonald lexicon", "lexicon", "lexicon_events.parquet"),
]
STUDENTS = [("student_teacher", "Distilled student (Claude labels)", "teacher"),
            ("student_market", "Control student (market labels)", "market")]
SEEDS = (0, 1, 2)
KEYS = ["n_obs", "n_days", "ic_mean", "ic_tstat", "ic_hit_rate", "ls_sharpe_gross", "ls_sharpe_net",
        "breakeven_cost_bps_per_side", "macro_f1"]


def fmt(x, nd=3):
    return "n/a" if x is None or pd.isna(x) else f"{x:.{nd}f}"


def over_seeds(rows: list[dict]) -> tuple[dict, dict]:
    """Mean and sample std over seeds of every scalar metric. Each seed is evaluated on its own first."""
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float, np.number))]
    df = pd.DataFrame([{k: r[k] for k in keys} for r in rows])
    return df.mean().to_dict(), df.std(ddof=1).to_dict()


def main():
    cfg = load_config()
    sig = cfg["paths"]["signals_dir"]
    events = load_events(cfg, splits=(SPLIT,))

    llm = pd.read_parquet(sig / METHODS[0][3])
    llm = llm.loc[llm["status"] == "ok", ["news_id", "llm_signal"]]
    sub = events.merge(llm, on="news_id", how="inner")
    for _, _, col, fname in METHODS[1:]:
        sub = sub.merge(pd.read_parquet(sig / fname)[["news_id", col]], on="news_id", how="inner")
    cols = [f"{s}_seed{i}" for _, _, s in STUDENTS for i in SEEDS]
    n_before = len(sub)
    sub = sub.merge(pd.read_parquet(sig / "student_events.parquet")[["news_id", *cols]], on="news_id", how="inner")
    assert len(sub) == n_before, "student scores are missing for some articles"
    # Every method must be scored on exactly the same articles, or the comparison is unfair.
    assert sub[[m[2] for m in METHODS] + cols].notna().all().all(), "missing scores on the shared subset"
    assert sub["news_id"].is_unique

    metrics = {}
    for key, _, col, _ in METHODS:
        metrics[key] = evaluate_splits(to_stock_day(sub, col), cfg, (SPLIT,))[SPLIT]

    def rho_teacher(col):
        return float(sub[col].corr(sub["llm_signal"], method="spearman"))

    agreement = {k: rho_teacher(c) for k, _, c, _ in METHODS if k != "llm_zero_shot"}
    seed_metrics, seed_std, seed_ics = {}, {}, {}
    for key, _, s in STUDENTS:
        days = {i: to_stock_day(sub, f"{s}_seed{i}") for i in SEEDS}
        rows = [{**evaluate_splits(days[i], cfg, (SPLIT,))[SPLIT],
                 "spearman_teacher": rho_teacher(f"{s}_seed{i}")} for i in SEEDS]
        seed_metrics[key] = {f"seed{i}": {k: m[k] for k in [*KEYS, "spearman_teacher"]} for i, m in zip(SEEDS, rows)}
        metrics[key], seed_std[key] = over_seeds(rows)
        agreement[key] = metrics[key]["spearman_teacher"]
        seed_ics[key] = pd.concat([daily_ic(days[i], min_names=cfg["eval"]["min_names_per_day"]) for i in SEEDS],
                                  axis=1).mean(axis=1)
    # Same days, same articles: the paired daily difference is a sharper test than comparing two t-stats.
    others = {k: daily_ic(to_stock_day(sub, c), min_names=cfg["eval"]["min_names_per_day"]) for k, _, c, _ in METHODS}
    others["student_market"] = seed_ics["student_market"]
    paired = {}
    for k, ic in others.items():
        s = ic_summary((seed_ics["student_teacher"] - ic).dropna())
        paired[k] = {"ic_diff_mean": s["ic_mean"], "t": s["ic_tstat"], "n_days": s["n_days"]}

    payload = {
        "split": SPLIT,
        "n_articles": len(sub),
        "n_stock_days": int(sub.groupby(["trade_date", "ticker"]).ngroups),
        "n_trade_days": int(sub["trade_date"].nunique()),
        "subset_rule": "articles Claude zero-shot scored with status ok (1 random article per stock-day, "
                       "every val day); FinBERT and lexicon scores looked up for the same news_ids; "
                       "students score the masked headline",
        "summary": {k: {m: metrics[k][m] for m in KEYS} for k in metrics},
        "students": {"aggregation": "each seed evaluated separately, then mean and sample std over 3 seeds",
                     "std_over_seeds": {k: {m: v[m] for m in [*KEYS, "spearman_teacher"]}
                                        for k, v in seed_std.items()},
                     "per_seed": seed_metrics},
        "spearman_with_teacher": agreement,
        "paired_daily_ic_student_teacher_minus": paired,
        "metrics": metrics,
    }
    path = write_result("val_same_subset", payload, cfg)

    print(f"### Same {len(sub):,} {SPLIT} articles ({payload['n_stock_days']:,} stock-days, "
          f"{payload['n_trade_days']} days)\n")
    print("| Method | IC | t-stat | IC hit rate | Sharpe gross | Sharpe net (5 bps/side) | Breakeven (bps/side) "
          "| Macro-F1 | Spearman with Claude |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, label in [(m[0], m[1]) for m in METHODS] + [(s[0], s[1]) for s in STUDENTS]:
        m, sd = metrics[key], seed_std.get(key)

        def c(k, nd, scale=1, unit="", m=m, sd=sd):
            return fmt(m[k] * scale, nd) + (f" ± {fmt(sd[k] * scale, nd)}" if sd else "") + unit

        rho = "-" if key == "llm_zero_shot" else fmt(agreement[key]) + (
            f" ± {fmt(sd['spearman_teacher'])}" if sd else "")
        print(f"| {label} | {c('ic_mean', 4)} | {c('ic_tstat', 2)} | {c('ic_hit_rate', 1, 100, '%')} "
              f"| {c('ls_sharpe_gross', 2)} | {c('ls_sharpe_net', 2)} | {c('breakeven_cost_bps_per_side', 1)} "
              f"| {c('macro_f1', 3)} | {rho} |")
    print("\nPaired daily IC, distilled student (seed mean) minus:")
    for k, d in paired.items():
        print(f"  {k:15s} {d['ic_diff_mean']:+.4f} (t {d['t']:+.2f}, {d['n_days']} days)")
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
