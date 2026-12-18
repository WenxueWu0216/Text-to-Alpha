"""Distillation report: four axes, val split only. No API calls, no model inference.

  python scripts/10_distill_report.py      # writes results/distill.json and results/distill.md

Reads the committed prediction files (results/distill/preds/, from 09_train_student.py), the
local val teacher labels (data/distill/bundle/teacher_val.parquet, from 09 prepare), the cached
val signals of Claude, FinBERT and the lexicon (data/signals/), and, if present,
results/distill/distill_serving.json (from 11_distill_serving.py).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import json

import pandas as pd

from t2a.config import load_config
from t2a.data.io import load_events
from t2a.distill.dataset import check_no_test_dates
from t2a.distill.report import downstream, human_agreement, markdown, teacher_agreement
from t2a.provenance import RESULTS_DIR, write_result

LABELS = {
    "llm_zero_shot": "Claude zero-shot (teacher)", "finbert": "FinBERT (headline, as benchmarked)",
    "finbert_base": "FinBERT (headline, as benchmarked)", "lexicon": "LM lexicon (sign)", "lexicon_lm": "LM lexicon",
    "finbert_ft": "FinBERT student", "deberta_v3_small": "DeBERTa-v3-small student",
    "qwen25_05b_lora": "Qwen2.5-0.5B LoRA student",
}
LABELS.update({f"{k}_confw": f"{v}, conf.-weighted" for k, v in list(LABELS.items()) if k.endswith(("_ft", "_small",
                                                                                                    "_lora"))})


def main():
    cfg = load_config()
    D = ROOT / cfg["distill"]["out_dir"]
    preds_dir = D / "preds"
    sig = cfg["paths"]["signals_dir"]
    teacher_val = pd.read_parquet(cfg["paths"]["distill_dir"] / "bundle" / "teacher_val.parquet")
    val_preds = {f.name.split("__")[0]: pd.read_csv(f) for f in sorted(preds_dir.glob("*__val.csv"))}
    if not val_preds:
        sys.exit(f"no predictions in {preds_dir}: run 09_train_student.py train / baseline first")
    students = [r for r in val_preds if r != "finbert_base"]
    lexicon = pd.read_parquet(sig / "lexicon_events.parquet")[["news_id", "lexicon"]]

    # ---- 1. teacher agreement ------------------------------------------------------------
    axis1 = teacher_agreement(teacher_val, val_preds, lexicon)

    # ---- 2. human labels -------------------------------------------------------------------
    ext = {ds: {f.name.split("__")[0]: pd.read_csv(f) for f in sorted(preds_dir.glob(f"*__{ds}.csv"))}
           for ds in cfg["distill"]["external"]}
    trained_on = {ds: s.get("trained_on_by", []) + [r + "_confw" for r in s.get("trained_on_by", [])]
                  for ds, s in cfg["distill"]["external"].items()}
    axis2 = human_agreement({ds: r for ds, r in ext.items() if r}, trained_on)

    # ---- 3. downstream on the 07_same_subset_table.py articles ----------------------------
    events = load_events(cfg, splits=("val",))
    llm = pd.read_parquet(sig / "llm_zero_shot_events.parquet")
    sub = events.merge(llm.loc[llm["status"] == "ok", ["news_id", "llm_signal"]], on="news_id")
    sub = sub.merge(pd.read_parquet(sig / "finbert_events.parquet")[["news_id", "finbert"]], on="news_id")
    sub = sub.merge(lexicon, on="news_id")
    n_same_subset = len(sub)
    for r in students:
        sub = sub.merge(val_preds[r][["news_id", "score"]].rename(columns={"score": r}), on="news_id")
    if len(sub) != n_same_subset:
        raise ValueError(f"students cover {len(sub)} of the {n_same_subset} same-subset articles")
    check_no_test_dates(sub, cfg)
    methods = {"llm_zero_shot": "llm_signal", "finbert": "finbert", "lexicon_lm": "lexicon", **{r: r for r in students}}
    axis3 = downstream(sub, methods, cfg, refs=("llm_zero_shot", "finbert"), boot=cfg["distill"]["bootstrap"])

    # ---- 4. serving + training metadata ---------------------------------------------------
    serving_path = D / "distill_serving.json"
    axis4 = json.loads(serving_path.read_text()) if serving_path.exists() else None
    training = {}
    for r in students:
        t = json.loads((D / f"train_{r}.json").read_text())
        training[r] = {k: t.get(k) for k in ("params_total", "params_trainable", "wall_clock_train_s", "best_epoch",
                                             "steps", "gpu", "device", "lora", "weighting", "git_commit", "versions")}
        training[r]["spec"] = t["spec"]

    payload = {"split": "val", "teacher_agreement": axis1, "human_agreement": axis2, "downstream": axis3,
               "serving": {k: axis4[k] for k in ("run", "machine", "rows", "parity_vs_torch", "cost_model",
                                                 "git_commit")} if axis4 else None,
               "training": training,
               "notes": {"teacher_val": "Claude zero-shot outputs (status ok) on the 07_same_subset_table.py articles",
                         "student_input": "masked headline + masked lead, as in the teacher prompt",
                         "finbert_input": "raw headline, max_length 64, as in the benchmark"}}
    path = write_result("distill", payload, cfg, RESULTS_DIR)
    md = markdown(payload, LABELS)
    doc = json.loads(path.read_text())
    (RESULTS_DIR / "distill.md").write_text(
        f"<!-- generated by scripts/10_distill_report.py from results/distill.json, "
        f"commit {doc['git_commit'][:7]} -->\n\n" + md)
    print(md)
    print(f"saved {path} and {RESULTS_DIR / 'distill.md'}")


if __name__ == "__main__":
    main()
