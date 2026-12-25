"""Export the distilled student (DeBERTa-v3-small, one regression output) to ONNX. Not the served model.

  python service/scripts/export_student.py      # models/distill_models/teacher_merged -> models/student-onnx

Same recipe as FinBERT (export_onnx.py): model.fp32.onnx, then model.fp16w.onnx with fp16 storage and
fp32 compute. Input is the MASKED headline (company names hidden), as in training.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from export_onnx import fp16_weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "models" / "distill_models")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "student-onnx")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    info = json.loads((a.src / "run_info.json").read_text())

    tok = AutoTokenizer.from_pretrained(a.src / "teacher_merged")
    # stored in fp16; compute in fp32
    model = AutoModelForSequenceClassification.from_pretrained(a.src / "teacher_merged", dtype=torch.float32).eval()
    tok.backend_tokenizer.save(str(a.out / "tokenizer.json"))
    (a.out / "student.json").write_text(json.dumps({
        "model": f"distilled-{info['base_model'].split('/')[-1]}", "seed": info["merged_seed"],
        "max_length": info["max_length"], "input": info["input"]}, indent=2))

    enc = tok(["Shares rise after strong earnings", "Guidance cut"], padding=True, return_tensors="pt")
    names = ["input_ids", "attention_mask"]
    fp32 = a.out / "model.fp32.onnx"
    with torch.inference_mode():
        torch.onnx.export(model, tuple(enc[n] for n in names), str(fp32), input_names=names, output_names=["logits"],
                          dynamic_axes={**{n: {0: "batch", 1: "seq"} for n in names}, "logits": {0: "batch"}},
                          opset_version=17, dynamo=False)
    fp16_weights(fp32, a.out / "model.fp16w.onnx")
    for f in sorted(a.out.iterdir()):
        print(f"{f.name:<18} {f.stat().st_size / 1e6:7.1f} MB")


if __name__ == "__main__":
    main()
