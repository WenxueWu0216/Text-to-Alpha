"""Distillation students: train on Claude's labels, predict val + human-labeled sets.

  python scripts/09_train_student.py prepare        # LOCAL: val teacher labels + Colab bundle (no API calls)
  python scripts/09_train_student.py baseline       # LOCAL or Colab: untrained FinBERT predictions
  python scripts/09_train_student.py train --student all --weighting both     # GPU (Colab/Kaggle T4)
  python scripts/09_train_student.py smoke          # tiny random models, CPU, a few steps (also run in CI)

prepare needs data/distill/teacher_train.parquet (03_run_llm.py --variant teacher) and
data/signals/llm_zero_shot_events.parquet. It writes data/distill/bundle/ (+ bundle.zip):
masked text and teacher labels only, no tickers, no returns. train reads only that bundle, so
a GPU notebook needs nothing else from data/. Predictions go to results/distill/preds/.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from t2a.config import REPO_ROOT, load_config
from t2a.distill.dataset import build_teacher_val, bundle_frame, check_no_test_dates


def bundle_dir(cfg: dict) -> Path:
    return cfg["paths"]["distill_dir"] / "bundle"


def cmd_prepare(cfg: dict, a) -> None:
    from t2a.data.io import load_events

    D = cfg["paths"]["distill_dir"]
    train = pd.read_parquet(D / "teacher_train.parquet")
    llm = pd.read_parquet(cfg["paths"]["signals_dir"] / "llm_zero_shot_events.parquet")
    val = build_teacher_val(llm, load_events(cfg, splits=("val",)), cfg)
    out = bundle_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    tb = bundle_frame(train, cfg)
    tb.to_parquet(out / "teacher_train.parquet", index=False)
    val.to_parquet(out / "teacher_val.parquet", index=False)
    shutil.make_archive(str(D / "bundle"), "zip", out)
    print(f"teacher train: {tb['distill_split'].value_counts().to_dict()} | teacher val: {len(val):,}")
    print("direction shares:", {s: g["direction"].value_counts(normalize=True).round(3).to_dict()
                                for s, g in pd.concat([tb, val]).groupby("distill_split")})
    print(f"saved {out} and {D / 'bundle.zip'} (upload the zip to Colab)")


def load_bundle(cfg: dict, d: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_parquet(d / "teacher_train.parquet")
    val = pd.read_parquet(d / "teacher_val.parquet")
    for df in (train, val):
        check_no_test_dates(df, cfg)
    return train[train["distill_split"] == "fit"], train[train["distill_split"] == "dev"], val


def externals(cfg: dict, skip: bool) -> dict[str, pd.DataFrame]:
    if skip:
        return {}
    from t2a.distill.external import load_external

    cache = cfg["paths"]["distill_dir"].parent / "external" / "hf"
    return {n: load_external(n, s, cache) for n, s in cfg["distill"]["external"].items()}


def out_dir(cfg: dict, a) -> Path:
    return Path(a.out) if a.out else REPO_ROOT / cfg["distill"]["out_dir"]


def cmd_train(cfg: dict, a) -> None:
    from t2a.distill.run import run_student
    from t2a.distill.train import StudentSpec

    fit, dev, val = load_bundle(cfg, Path(a.data_dir) if a.data_dir else bundle_dir(cfg))
    ext = externals(cfg, a.skip_external)
    students = cfg["distill"]["students"]
    names = list(students) if a.student == "all" else a.student.split(",")
    weightings = ["none", cfg["distill"]["ablation_weighting"]] if a.weighting == "both" else [a.weighting]
    print(f"fit {len(fit):,} | dev {len(dev):,} | val {len(val):,} | external {list(ext)}")
    for name in names:
        for w in weightings:
            run_student(StudentSpec.from_config(name, students[name]), fit, dev, val, ext, cfg, out_dir(cfg, a),
                        seed=cfg["distill"]["seed"], weighting=w, max_steps=a.max_steps,
                        save_model_dir=Path(a.save_models) if a.save_models else None)


def cmd_baseline(cfg: dict, a) -> None:
    from t2a.data.io import load_events
    from t2a.distill.run import run_finbert_baseline

    val_ids = pd.read_parquet(bundle_dir(cfg) / "teacher_val.parquet", columns=["news_id"])
    ev = load_events(cfg, splits=("val",), columns=["news_id", "title", "trade_date"])
    heads = val_ids.merge(ev, on="news_id", how="left")
    assert heads["title"].notna().all()
    run_finbert_baseline(cfg, heads, externals(cfg, a.skip_external), out_dir(cfg, a))


def cmd_smoke(cfg: dict, a) -> None:
    from t2a.distill.run import smoke

    d = Path(a.out) if a.out else cfg["paths"]["distill_dir"] / "smoke"
    res = smoke(cfg, d, max_steps=a.max_steps or 2)
    print(f"smoke OK: {list(res)} -> {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "train", "baseline", "smoke"])
    ap.add_argument("--student", default="all", help="'all' or comma-separated names from distill.students")
    ap.add_argument("--weighting", default="none", choices=["none", "confidence", "both"])
    ap.add_argument("--data-dir", help="bundle directory (default data/distill/bundle)")
    ap.add_argument("--out", help="output directory (default distill.out_dir)")
    ap.add_argument("--save-models", help="save each trained student here (HF format, for ONNX export)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--skip-external", action="store_true", help="no download of the human-labeled sets")
    a = ap.parse_args()
    cfg = load_config()
    {"prepare": cmd_prepare, "train": cmd_train, "baseline": cmd_baseline, "smoke": cmd_smoke}[a.command](cfg, a)


if __name__ == "__main__":
    main()
