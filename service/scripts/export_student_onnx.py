"""Export a distilled student (saved by scripts/09_train_student.py --save-models) to ONNX, the
same way export_onnx.py exports FinBERT, and check parity with PyTorch.

  python service/scripts/export_student_onnx.py --model-dir models/students/qwen25_05b_lora \
      --out models/students-onnx/qwen25_05b_lora

Writes model.fp32.onnx (reference), model.fp16w.onnx (fp16 storage, fp32 compute, via the same
fp16_weights as the served FinBERT), tokenizer.json, labels.json (+ pad_token, input_template,
so service/app/model.py can serve it) and parity.json: max |prob diff| of fp32 ONNX and fp16w
ONNX vs the PyTorch model, on the given texts run through the service's own code path.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "service"), str(ROOT / "service" / "scripts")]

import numpy as np

from export_onnx import fp16_weights  # same function that builds the served FinBERT file

LABELS = ("positive", "negative", "neutral")


def export_student(model_dir: Path, out: Path, opset: int = 17) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    meta = json.loads((model_dir / "distill_meta.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    # eager attention: the traced graph then has no SDPA/mask-builder control flow
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=torch.float32,
                                                               attn_implementation="eager").eval()
    tok.backend_tokenizer.save(str(out / "tokenizer.json"))
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    assert set(id2label.values()) == set(LABELS), id2label
    (out / "labels.json").write_text(json.dumps({
        "id2label": id2label, "max_length": meta["max_length"], "model": f"distilled:{meta['run']}",
        "base_model": meta["base_model"], "revision": meta["revision"], "pad_token": tok.pad_token,
        "input_template": meta["input_template"]}, indent=2))

    names = [n for n in ("input_ids", "attention_mask", "token_type_ids") if n in tok.model_input_names]

    class Logits(torch.nn.Module):  # keyword inputs, whatever the architecture's argument order
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, *args):
            return self.m(**dict(zip(names, args))).logits

    sample = tok(["Headline: the Company beats estimates", "Headline: guidance cut, shares fall sharply"],
                 padding=True, return_tensors="pt")
    fp32 = out / "model.fp32.onnx"
    with torch.inference_mode():
        torch.onnx.export(Logits(model), tuple(sample[n] for n in names), str(fp32), input_names=names,
                          output_names=["logits"], opset_version=opset, dynamo=False,
                          dynamic_axes={**{n: {0: "batch", 1: "seq"} for n in names}, "logits": {0: "batch"}})
    fp16_weights(fp32, out / "model.fp16w.onnx")
    return {"inputs": names, "files_mb": {f.name: round(f.stat().st_size / 1e6, 1) for f in sorted(out.iterdir())
                                          if f.suffix in (".onnx", ".data") or f.name.endswith(".onnx.data")}}


def parity(model_dir: Path, onnx_dir: Path, headlines: list[str]) -> dict:
    """Torch vs the service's ONNX path (same tokenizer file, template, micro-batching)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from app.model import OnnxFinBert

    meta = json.loads((onnx_dir / "labels.json").read_text())
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=torch.float32).eval()
    texts = [meta["input_template"].replace("{headline}", h) for h in headlines]
    ref = []
    with torch.inference_mode():
        for t in texts:  # one at a time: no padding effects in the reference
            enc = tok([t], truncation=True, max_length=meta["max_length"], return_tensors="pt")
            enc = {k: v for k, v in enc.items() if k in tok.model_input_names}
            ref.append(torch.softmax(model(**enc).logits.float(), -1)[0].numpy())
    ref = np.array(ref)
    ids = {lab: int(i) for i, lab in meta["id2label"].items()}
    ref_score = ref[:, ids["positive"]] - ref[:, ids["negative"]]
    out = {"n_texts": len(texts)}
    for f in ("model.fp32.onnx", "model.fp16w.onnx"):
        m = OnnxFinBert(onnx_dir, f)
        p = m.probabilities(headlines)  # raw headlines: the service applies the template itself
        score = p[:, m.ids["positive"]] - p[:, m.ids["negative"]]
        out[f] = {"max_abs_prob_diff": float(np.abs(p[:, [m.ids[lab] for lab in LABELS]]
                                                    - ref[:, [ids[lab] for lab in LABELS]]).max()),
                  "max_abs_score_diff": float(np.abs(score - ref_score).max()),
                  "argmax_agreement": float((p.argmax(1) == ref.argmax(1)).mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-parity", type=int, default=200)
    a = ap.parse_args()
    info = export_student(a.model_dir, a.out)
    import pandas as pd

    heads = pd.read_parquet(ROOT / "service/eval_fixture/val_fixture.parquet", columns=["title"])["title"]
    info["parity"] = parity(a.model_dir, a.out, heads.head(a.n_parity).tolist())
    (a.out / "parity.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
