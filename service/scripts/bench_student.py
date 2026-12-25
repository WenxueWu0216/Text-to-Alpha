"""1-thread CPU latency of the distilled student vs FinBERT, both ONNX fp16w, on the same val articles.

  python service/scripts/bench_student.py     # writes results/student_latency.json, about 1 minute

Run it on an idle machine. Also checks the ONNX scores against the PyTorch scores behind the results table.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "service")]

import platform

import numpy as np
import pandas as pd

from app.model import OnnxFinBert
from student.model import OnnxStudent
from t2a.config import load_config
from t2a.data.io import load_events
from t2a.provenance import write_result

N, REPEATS, N_SINGLE = 1000, 2, 200


def main():
    cfg = load_config()
    st = pd.read_parquet(cfg["paths"]["signals_dir"] / "student_events.parquet").sample(N, random_state=0)
    titles = load_events(cfg, splits=("val",), columns=["news_id", "title"]).set_index("news_id")["title"]
    models = ROOT / "models"
    student = OnnxStudent(models / "student-onnx", num_threads=1)
    finbert = OnnxFinBert(models / "finbert-onnx", num_threads=1)
    runs = {"student": (student.scores, st["masked_headline"].tolist()),
            "finbert": (finbert.probabilities, titles.loc[st["news_id"]].tolist())}

    seconds, single = {k: [] for k in runs}, {}
    for fn, texts in runs.values():
        fn(texts[:16])  # warm-up
    for _ in range(REPEATS):  # alternate, so drift in machine load hits both models
        for k, (fn, texts) in runs.items():
            t0 = time.perf_counter()
            out = fn(texts)
            seconds[k].append(time.perf_counter() - t0)
            if k == "student":
                gap = float(np.abs(out - st["teacher_seed2"].to_numpy()).max())
    assert gap < 0.01, f"ONNX differs from the evaluated PyTorch student by {gap}"
    for k, (fn, texts) in runs.items():
        lat = []
        for t in texts[:N_SINGLE]:
            t0 = time.perf_counter()
            fn([t])
            lat.append((time.perf_counter() - t0) * 1000)
        single[k] = lat

    res = {k: {"seconds_per_1k_articles": min(seconds[k]) * 1000 / N, "all_runs_s": seconds[k],
               "single_p50_ms": float(np.percentile(single[k], 50)),
               "single_p95_ms": float(np.percentile(single[k], 95)),
               "model_file_mb": round((models / f"{k}-onnx" / "model.fp16w.onnx").stat().st_size / 1e6, 1)}
           for k in runs}
    write_result("student_latency", {
        "machine": f"{platform.system()} {platform.machine()}", "threads": 1, "n_articles": N,
        "micro_batch": 8, "onnx_vs_torch_max_abs_diff": gap, "models": res}, cfg)
    for k, r in res.items():
        print(k, r)
    print("student ONNX vs PyTorch, max abs diff:", gap)


if __name__ == "__main__":
    main()
