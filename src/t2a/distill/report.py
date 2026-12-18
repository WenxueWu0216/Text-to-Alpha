"""The four axes of the distillation report, as pure functions of prediction frames.

  1. teacher agreement on val (vs Claude's labels)
  2. human-labeled ground truth (PhraseBank AllAgree, Twitter financial news)
  3. downstream signal through the shared evaluator, same val articles as 07_same_subset_table.py,
     with paired day-block bootstrap CIs for differences to Claude (and to FinBERT)
  4. serving cost (read from 11_distill_serving.py's output)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from t2a.distill.dataset import CLASSES
from t2a.distill.metrics import agreement, paired_bootstrap_diff, sign_class
from t2a.eval.metrics import TRADING_DAYS, daily_ic, long_short_book, net_returns
from t2a.eval.report import evaluate_splits
from t2a.signals.aggregate import to_stock_day

PROB_COLS = [f"p_{c}" for c in CLASSES]
DOWNSTREAM_KEYS = ["n_obs", "n_days", "ic_mean", "ic_tstat", "ic_hit_rate", "ls_sharpe_gross", "ls_sharpe_net",
                   "breakeven_cost_bps_per_side", "macro_f1"]


def teacher_agreement(teacher_val: pd.DataFrame, preds: dict[str, pd.DataFrame],
                      lexicon: pd.DataFrame | None = None) -> dict:
    """preds: run -> frame(news_id, p_*). Every method is scored on the same news_ids."""
    t = teacher_val[["news_id", "direction"]]
    out = {}
    for run, p in preds.items():
        m = t.merge(p, on="news_id", how="inner")
        if len(m) != len(t):
            raise ValueError(f"{run}: predictions cover {len(m)} of {len(t)} val articles")
        out[run] = agreement(m["direction"].tolist(), probs=m[PROB_COLS].to_numpy())
    if lexicon is not None:
        m = t.merge(lexicon, on="news_id", how="inner")
        out["lexicon"] = {**agreement(m["direction"].tolist(), y_pred=sign_class(m["lexicon"])),
                          "rule": "sign of the lexicon score (0 -> neutral); no probabilities, no ECE"}
    return out


def human_agreement(preds: dict[str, dict[str, pd.DataFrame]], trained_on: dict[str, list[str]]) -> dict:
    """preds: dataset -> run -> frame(id, p_*, label)."""
    out = {}
    for ds, runs in preds.items():
        out[ds] = {run: {**agreement(p["label"].tolist(), probs=p[PROB_COLS].to_numpy()),
                         "trained_on_this_data": run in trained_on.get(ds, [])}
                   for run, p in runs.items()}
    return out


def _daily(stock_day: pd.DataFrame, cfg: dict) -> tuple[pd.Series, pd.Series]:
    e = cfg["eval"]
    ic = daily_ic(stock_day, min_names=e["min_names_per_day"])
    net = net_returns(long_short_book(stock_day, e["min_names_per_day"]), e["cost_bps_per_side"])
    return ic, net


def _sharpe(x: np.ndarray) -> float:
    s = np.std(x, ddof=1)
    return float(np.mean(x) / s * np.sqrt(TRADING_DAYS)) if s > 0 else np.nan


def downstream(sub: pd.DataFrame, methods: dict[str, str], cfg: dict, refs: tuple[str, ...] = ("llm_zero_shot",),
               boot: dict | None = None) -> dict:
    """sub: val events (one row per article, with returns) + one score column per method.

    methods: key -> score column. Each method is evaluated by the shared evaluator on the
    same rows; differences to each ref are bootstrapped over days, pairing the same days.
    """
    boot = boot or {"n_boot": 2000, "block_days": 5, "seed": 0}
    if sub[list(methods.values())].isna().any().any():
        raise ValueError("missing scores on the shared subset")
    metrics, ics, nets = {}, {}, {}
    for key, col in methods.items():
        sd = to_stock_day(sub, col)
        metrics[key] = {k: evaluate_splits(sd, cfg, ("val",))["val"][k] for k in DOWNSTREAM_KEYS}
        ics[key], nets[key] = _daily(sd, cfg)
    ic_df, net_df = pd.DataFrame(ics), pd.DataFrame(nets)
    kw = {"n_boot": boot["n_boot"], "block": boot["block_days"], "seed": boot["seed"]}
    diffs = {}
    for ref in refs:
        for key in methods:
            if key == ref:
                continue
            diffs.setdefault(ref, {})[key] = {
                "ic_mean": paired_bootstrap_diff(ic_df, key, ref, np.mean, **kw),
                "ic_hit_rate": paired_bootstrap_diff(ic_df, key, ref, lambda x: float((x > 0).mean()), **kw),
                "ls_sharpe_net": paired_bootstrap_diff(net_df, key, ref, _sharpe, **kw),
            }
    return {"n_articles": len(sub), "n_trade_days": int(sub["trade_date"].nunique()), "metrics": metrics,
            "diff_vs": diffs, "daily_ic_corr": ic_df.corr().round(4).to_dict()}


def _f(x, nd=3, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x * 100:.{nd}f}%" if pct else f"{x:.{nd}f}"


def _ci(d: dict, nd=4) -> str:
    return f"{d['diff']:+.{nd}f} [{d['ci_low']:+.{nd}f}, {d['ci_high']:+.{nd}f}]"


def markdown(payload: dict, labels: dict[str, str]) -> str:
    name = lambda k: labels.get(k, k)
    L = []
    a1 = payload.get("teacher_agreement")
    if a1:
        n = next(iter(a1.values()))["n"]
        L += [f"### 1. Agreement with Claude's labels (val, {n:,} articles)", "",
              "| Method | Accuracy | Macro-F1 | Cohen's kappa | ECE |", "|---|---:|---:|---:|---:|"]
        L += [f"| {name(k)} | {_f(m['accuracy'])} | {_f(m['macro_f1'])} | {_f(m['cohen_kappa'])} | {_f(m['ece'])} |"
              for k, m in a1.items()]
        L.append("")
    a2 = payload.get("human_agreement")
    if a2:
        sets = list(a2)
        L += ["### 2. Human-labeled ground truth", "",
              "| Method | " + " | ".join(f"{s} acc | {s} macro-F1 | {s} kappa | {s} ECE" for s in sets) + " |",
              "|---|" + "---:|" * (4 * len(sets))]
        runs = list(dict.fromkeys(r for s in sets for r in a2[s]))
        for r in runs:
            cells = []
            for s in sets:
                m = a2[s].get(r)
                flag = " †" if m and m["trained_on_this_data"] else ""
                cells += ([f"{_f(m['accuracy'])}{flag}", _f(m["macro_f1"]), _f(m["cohen_kappa"]), _f(m["ece"])]
                          if m else ["n/a"] * 4)
            L.append(f"| {name(r)} | " + " | ".join(cells) + " |")
        L += ["", "† trained on this data: ProsusAI/finbert was fine-tuned on Financial PhraseBank, so FinBERT "
              "and the FinBERT student are scored on sentences they have seen. Their PhraseBank numbers are "
              "inflated and are not comparable with the other rows.", ""]
    a3 = payload.get("downstream")
    if a3:
        ref = "llm_zero_shot"
        d = a3["diff_vs"].get(ref, {})
        L += [f"### 3. Downstream signal (val, same {a3['n_articles']:,} articles, {a3['n_trade_days']} days)", "",
              "| Method | IC | t-stat | IC hit rate | Sharpe gross | Sharpe net (5 bps) | IC - Claude [95% CI] "
              "| Sharpe net - Claude [95% CI] |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for k, m in a3["metrics"].items():
            dk = d.get(k)
            L.append(f"| {name(k)} | {_f(m['ic_mean'], 4)} | {_f(m['ic_tstat'], 2)} | {_f(m['ic_hit_rate'], 1, True)} "
                     f"| {_f(m['ls_sharpe_gross'], 2)} | {_f(m['ls_sharpe_net'], 2)} "
                     f"| {_ci(dk['ic_mean']) if dk else '-'} | {_ci(dk['ls_sharpe_net'], 2) if dk else '-'} |")
        L += ["", "CIs: paired circular block bootstrap over days (same days for both methods), "
              f"{next(iter(d.values()))['ic_mean']['n_boot'] if d else ''} resamples, "
              f"{next(iter(d.values()))['ic_mean']['block_days'] if d else ''}-day blocks.", ""]
    a4 = payload.get("serving")
    if a4:
        rows = a4["rows"]
        L += [f"### 4. Serving cost ({a4['machine']['cpu']}, {a4['machine']['threads']} thread)", "",
              "| Model | File | Memory (Cloud Run) | p50 / p95, 1 headline | p50 / p95, 32 headlines "
              "| $ per 1K articles |",
              "|---|---:|---:|---:|---:|---:|"]
        for k, r in rows.items():
            f = f"{r['model_file_mb']:.0f} MB" if "model_file_mb" in r else "-"
            mem = f"{r['cloud_run_memory_gib']:g} GiB" if "cloud_run_memory_gib" in r else "-"
            b32 = (f"{r['p50_ms_32_headlines']:,.0f} / {r['p95_ms_32_headlines']:,.0f} ms"
                   if "p50_ms_32_headlines" in r else "-")
            L.append(f"| {name(k)} | {f} | {mem} | {r['p50_ms_1_headline']:,.0f} / {r['p95_ms_1_headline']:,.0f} ms "
                     f"| {b32} | ${r['usd_per_1k_articles']:.4f} |")
        L += ["", "Local models: Cloud Run list price for the measured CPU time at batch 32 (free tier, idle "
              "time and cold starts ignored). Claude: measured Batch API cost; its latency is one sync API call.", ""]
    tr = payload.get("training")
    if tr:
        L += ["### Training", "", "| Run | Trainable / total params | Train time | Best epoch | Device |",
              "|---|---:|---:|---:|---|"]
        for r, t in tr.items():
            L.append(f"| {name(r)} | {t['params_trainable'] / 1e6:,.1f}M / {t['params_total'] / 1e6:,.1f}M "
                     f"| {t['wall_clock_train_s'] / 60:.1f} min | {t['best_epoch']} | {t['gpu'] or t['device']} |")
        L.append("")
    return "\n".join(L)
