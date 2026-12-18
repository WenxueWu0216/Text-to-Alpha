"""Axis 4 of the distillation report: what would it cost to serve a student instead of Claude?

  python scripts/11_distill_serving.py --run qwen25_05b_lora      # after 09 train --save-models models/students

1. Export the student to ONNX exactly like the served FinBERT (service/scripts/export_student_onnx.py:
   fp32 reference + fp16-stored weights) and check parity with the PyTorch outputs.
2. Benchmark FinBERT and the student through the SAME service code (service/scripts/bench_latency.py,
   HTTP round trip, sequential requests, fixture headlines), on THIS machine, same thread count.
   Latency numbers are only comparable within one run of this script.
3. Peak memory of a process that loads the model and scores 32 headlines -> Cloud Run memory size.
4. $ per 1K articles at Cloud Run list prices (distill.serving_cost) from the batch-32 p50 time per
   headline, next to Claude's measured $/1K (results/llm_zero_shot.json).

Writes results/distill/distill_serving.json (git commit + config via t2a.provenance).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "service"), str(ROOT / "service" / "scripts")]

from t2a.config import load_config
from t2a.provenance import write_result

CLOUD_RUN_MEMORY_STEPS_GIB = (0.5, 1, 2, 4, 8, 16)


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def peak_rss_mb(model_dir: Path, model_file: str, threads: int) -> float:
    """Load + score 32 fixture headlines in a fresh process; its peak resident memory."""
    code = f"""
import resource, sys
sys.path.insert(0, {str(ROOT / 'service')!r})
import pandas as pd
from app.model import OnnxFinBert
m = OnnxFinBert({str(model_dir)!r}, {model_file!r}, num_threads={threads})
h = pd.read_parquet({str(ROOT / 'service/eval_fixture/val_fixture.parquet')!r}, columns=['title'])['title']
m.predict(h.head(32).tolist())
try:  # Linux: VmHWM is this process image's own peak (ru_maxrss survives exec and reports the parent's)
    hwm = [x for x in open('/proc/self/status') if x.startswith('VmHWM')][0]
    print(int(hwm.split()[1]) / 1024)
except OSError:  # macOS: ru_maxrss in bytes
    print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024)
"""
    return float(subprocess.run([sys.executable, "-c", code], check=True, capture_output=True,
                                text=True).stdout.strip().splitlines()[-1])


def bench(model_dir: Path, label: str, n: int, threads: int, out: Path) -> dict:
    env = {**os.environ, "T2A_MODEL_DIR": str(model_dir), "T2A_MODEL_FILE": "model.fp16w.onnx",
           "T2A_NUM_THREADS": str(threads)}
    subprocess.run([sys.executable, str(ROOT / "service/scripts/bench_latency.py"), "--label", label,
                    "--n", str(n), "--warmup", "3", "--out", str(out)], check=True, env=env)
    return json.loads(out.read_text())["measurements"][label]


def cost_per_1k(ms_per_headline: float, memory_gib: float, vcpu: int, prices: dict, batch: int = 32) -> float:
    seconds = ms_per_headline / 1000 * 1000  # per 1K articles
    requests = 1000 / batch
    return (seconds * (vcpu * prices["vcpu_usd_per_s"] + memory_gib * prices["gib_usd_per_s"])
            + requests * prices["usd_per_million_requests"] / 1e6)


def memory_step(rss_mb: float, headroom: float = 1.25) -> float:
    need = rss_mb * headroom / 1024
    return next(s for s in CLOUD_RUN_MEMORY_STEPS_GIB if s >= need)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="student run name, e.g. qwen25_05b_lora")
    ap.add_argument("--model-dir", type=Path, help="HF model dir (default models/students/<run>)")
    ap.add_argument("--onnx-dir", type=Path, help="default models/students-onnx/<run>")
    ap.add_argument("--finbert-dir", type=Path, default=ROOT / "models" / "finbert-onnx")
    ap.add_argument("--n", type=int, default=100, help="requests per batch size (bench_latency --n)")
    ap.add_argument("--threads", type=int, default=1, help="1 = the Cloud Run setting (T2A_NUM_THREADS=1)")
    ap.add_argument("--note", default="", help="free text stored with the result, e.g. 'untrained weights'")
    ap.add_argument("--out-name", default="distill_serving")
    a = ap.parse_args()
    cfg = load_config()
    out_dir = ROOT / cfg["distill"]["out_dir"]
    model_dir = a.model_dir or ROOT / "models" / "students" / a.run
    onnx_dir = a.onnx_dir or ROOT / "models" / "students-onnx" / a.run

    import pandas as pd

    from export_student_onnx import export_student, parity

    if not (onnx_dir / "model.fp16w.onnx").exists():
        export_student(model_dir, onnx_dir)
    heads = pd.read_parquet(ROOT / "service/eval_fixture/val_fixture.parquet", columns=["title"])["title"]
    par = parity(model_dir, onnx_dir, heads.head(200).tolist())
    if not (a.finbert_dir / "model.fp16w.onnx").exists():
        from export_onnx import DEFAULT_MODEL, DEFAULT_REVISION, export

        export(DEFAULT_MODEL, DEFAULT_REVISION, a.finbert_dir)

    tmp = out_dir / f".{a.out_name}_latency.json"
    tmp.unlink(missing_ok=True)
    prices, vcpu = cfg["distill"]["serving_cost"], cfg["distill"]["serving_cost"]["vcpu"]
    rows = {}
    for label, d in (("finbert", a.finbert_dir), (a.run, onnx_dir)):
        m = bench(d, label, a.n, a.threads, tmp)
        rss = peak_rss_mb(d, "model.fp16w.onnx", a.threads)
        mem = memory_step(rss)
        by_b = {r["batch_size"]: r for r in m["runs"]}
        rows[label] = {
            "model": m["model"], "model_file_mb": round((d / "model.fp16w.onnx").stat().st_size / 1e6, 1),
            "peak_rss_mb": round(rss, 1), "cloud_run_memory_gib": mem,
            "p50_ms_1_headline": by_b[1]["p50_ms"], "p95_ms_1_headline": by_b[1]["p95_ms"],
            "p50_ms_32_headlines": by_b[32]["p50_ms"], "p95_ms_32_headlines": by_b[32]["p95_ms"],
            "ms_per_headline_batch32_p50": by_b[32]["ms_per_headline_p50"],
            "usd_per_1k_articles": cost_per_1k(by_b[32]["ms_per_headline_p50"], mem, vcpu, prices),
        }
    tmp.unlink(missing_ok=True)

    llm = json.loads((ROOT / "results" / "llm_zero_shot.json").read_text())
    rows["claude_zero_shot"] = {
        "model": llm["model"], "p50_ms_1_headline": llm["latency"]["p50_s"] * 1000,
        "p95_ms_1_headline": llm["latency"]["p95_s"] * 1000,
        "latency_source": f"{llm['latency']['n_sync_calls']} sync API calls, 1 article each (llm_zero_shot.json)",
        "usd_per_1k_articles": llm["cost_usd_per_1k_articles"]["batch_price"],
        "usd_per_1k_articles_sync": llm["cost_usd_per_1k_articles"]["list_price"],
    }
    payload = {
        "run": a.run, "note": a.note, "parity_vs_torch": par,
        "machine": {"cpu": cpu_model(), "os": platform.platform(), "threads": a.threads},
        "method": "service/scripts/bench_latency.py: HTTP round trip through service/app, sequential requests, "
                  "fixture headlines; same machine and thread count for every local model",
        "cost_model": {**prices, "rule": "batch-32 p50 seconds per headline x (vCPU + memory) list price, plus the "
                                         "per-request charge; memory = smallest Cloud Run size >= 1.25 x peak RSS; "
                                         "ignores the free tier, idle time and cold starts"},
        "rows": rows,
    }
    path = write_result(a.out_name, payload, cfg, out_dir)
    print(json.dumps(rows, indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
