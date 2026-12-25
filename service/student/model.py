"""Distilled student on CPU via onnxruntime: one regression output per masked headline.

Not used by the live service (service/app). Same runtime recipe as app.model.OnnxFinBert:
fp16-stored weights, fp32 compute, length-sorted micro-batches.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

MODEL_FILE = "model.fp16w.onnx"


class OnnxStudent:
    device = "cpu"

    def __init__(self, model_dir: str | Path, model_file: str = MODEL_FILE,
                 num_threads: int | None = None, micro_batch: int = 8):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = Path(model_dir)
        meta = json.loads((d / "student.json").read_text())
        self.name = meta["model"]
        self.variant = model_file.removeprefix("model.").removesuffix(".onnx")
        self.micro_batch = micro_batch
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(max_length=meta["max_length"])
        self.tok.no_padding()
        self.pad_id = self.tok.token_to_id("[PAD]")
        so = ort.SessionOptions()
        if num_threads:
            so.intra_op_num_threads = num_threads
        self.sess = ort.InferenceSession(str(d / model_file), so, providers=["CPUExecutionProvider"])
        self._lock = threading.Lock()

    def scores(self, texts: list[str]) -> np.ndarray:
        """Predicted Claude score (direction x confidence), in input order. Not clipped to [-1, 1]."""
        encs = [e.ids for e in self.tok.encode_batch(texts)]
        order = np.argsort([len(e) for e in encs], kind="stable")
        out = np.empty(len(texts))
        with self._lock:
            for s in range(0, len(order), self.micro_batch):
                idx = order[s:s + self.micro_batch]
                ids = np.full((len(idx), max(len(encs[i]) for i in idx)), self.pad_id, dtype=np.int64)
                mask = np.zeros_like(ids)
                for row, i in enumerate(idx):
                    ids[row, :len(encs[i])] = encs[i]
                    mask[row, :len(encs[i])] = 1
                out[idx] = self.sess.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0][:, 0]
        return out
