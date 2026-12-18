"""Train one student on the teacher's labels.

Plain PyTorch loop (no Trainer) so every choice is visible and logged:
  - target: the teacher's 3-class direction; optional per-example weight = teacher confidence
    (the soft-label ablation: confident teacher labels count more in the loss)
  - AdamW + linear warmup/decay, gradient clipping at 1.0, fp16 autocast on CUDA
  - early stopping on dev macro-F1 against the teacher (dev = last 10% of train days)
  - the best epoch's weights are restored; a LoRA student is merged into its base afterwards,
    so every student is saved and exported as a plain sequence-classification model
"""
from __future__ import annotations

import math
import os
import platform
import random
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from t2a.distill.dataset import CLASSES, student_text
from t2a.distill.metrics import agreement
from t2a.distill.predict import encode, predict_proba


@dataclass
class StudentSpec:
    name: str
    model: str                       # HF id, or "tiny:<arch>" for the offline smoke models
    revision: str | None = None      # pinned HF commit
    method: str = "full"             # full | lora
    lr: float = 2e-5
    epochs: int = 4
    batch_size: int = 32
    grad_accum: int = 1
    max_length: int = 256
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    patience: int = 2
    eval_batch_size: int = 64
    amp: str = "fp16"                # fp16 | none (T4 has no fast bf16)
    lora: dict = field(default_factory=dict)

    @classmethod
    def from_config(cls, name: str, d: dict) -> StudentSpec:
        known = set(cls.__dataclass_fields__)
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"student {name}: unknown keys {sorted(unknown)}")
        d = {**d, **{k: float(d[k]) for k in ("lr", "weight_decay", "warmup_ratio") if k in d}}  # YAML: 2e-5 is a str
        return cls(name=name, **d)


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def pick_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_params(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def class_ids_for(id2label: dict) -> list[int]:
    """The model's label id for each of CLASSES, read from its config (never assumed).

    ProsusAI/finbert is {0: positive, 1: negative, 2: neutral}; fresh heads use CLASSES order.
    """
    label2id = {str(v).lower(): int(k) for k, v in id2label.items()}
    return [label2id[c] for c in CLASSES]


def load_student(spec: StudentSpec, smoke_texts: list[str] | None = None, seed: int = 0):
    """-> (model, tokenizer, class_ids). class_ids[i] = the model's label id for CLASSES[i].

    A backbone whose head already predicts negative/neutral/positive (ProsusAI/finbert) keeps
    its trained head and its own label order: that is what "continue fine-tuning" means.
    Any other backbone gets a fresh 3-way head in CLASSES order.
    """
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    fresh = {"id2label": dict(enumerate(CLASSES)), "label2id": {c: i for i, c in enumerate(CLASSES)}}
    if spec.model.startswith("tiny:"):
        from t2a.distill.tiny import tiny_model, tiny_tokenizer

        tok = tiny_tokenizer(smoke_texts or ["empty"])
        model = tiny_model(spec.model.removeprefix("tiny:"), tok, fresh["id2label"], seed)
    else:
        tok = AutoTokenizer.from_pretrained(spec.model, revision=spec.revision)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        cfg = AutoConfig.from_pretrained(spec.model, revision=spec.revision)
        own = {str(v).lower() for v in (cfg.id2label or {}).values()}
        kw = {} if own == set(CLASSES) else {"num_labels": len(CLASSES), **fresh}
        # fp32 master weights: transformers 5 otherwise keeps the checkpoint's dtype (deberta-v3-small
        # is stored in fp16, Qwen2.5 in bf16) and AdamW on fp16 weights turns the loss into NaN in
        # one step. fp16 is used only for the forward/backward math, via autocast on CUDA.
        model = AutoModelForSequenceClassification.from_pretrained(
            spec.model, revision=spec.revision, pad_token_id=tok.pad_token_id, dtype=torch.float32, **kw)
    model.config.pad_token_id = tok.pad_token_id  # Qwen2 pools the last non-pad token
    class_ids = class_ids_for(model.config.id2label)
    if spec.method == "lora":
        from peft import LoraConfig, TaskType, get_peft_model

        L = spec.lora
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.SEQ_CLS, r=L["r"], lora_alpha=L["alpha"], lora_dropout=L.get("dropout", 0.0),
            target_modules=list(L["target_modules"])))  # SEQ_CLS also trains the new head ("score")
    elif spec.method != "full":
        raise ValueError(f"unknown method {spec.method!r}")
    return model, tok, class_ids


def texts_of(df: pd.DataFrame) -> list[str]:
    # an empty lead is "" for the teacher; CSV round trips turn it into NaN
    return [student_text(t, b) for t, b in zip(df["title_masked"], df["body_masked"].fillna(""))]


def _dev_metrics(model, tok, class_ids, texts, directions, spec, device) -> dict:
    probs = predict_proba(model, tok, texts, class_ids, spec.max_length, spec.eval_batch_size, device)
    m = agreement(directions, probs=probs)
    idx = np.array([CLASSES.index(d) for d in directions])
    m["loss"] = float(-np.log(np.clip(probs[np.arange(len(idx)), idx], 1e-12, 1)).mean())
    return m


def train_student(spec: StudentSpec, fit: pd.DataFrame, dev: pd.DataFrame, seed: int = 0,
                  weighting: str = "none", device=None, max_steps: int | None = None, log=print):
    """-> (model, tokenizer, class_ids, info). fit/dev: title_masked, body_masked, direction, confidence."""
    import torch
    import torch.nn.functional as F
    from transformers import get_linear_schedule_with_warmup

    if weighting not in ("none", "confidence"):
        raise ValueError(weighting)
    set_seed(seed)
    fit_texts, dev_texts = texts_of(fit), texts_of(dev)
    model, tok, class_ids = load_student(spec, smoke_texts=fit_texts + dev_texts, seed=seed)
    device = device or pick_device()
    model.to(device)
    n_total, n_trainable = count_params(model)

    y = torch.tensor([class_ids[CLASSES.index(d)] for d in fit["direction"]])
    w = torch.tensor(fit["confidence"].astype(float).to_numpy() if weighting == "confidence"
                     else np.ones(len(fit)), dtype=torch.float32)
    steps_per_epoch = math.ceil(len(fit) / (spec.batch_size * spec.grad_accum))
    total_steps = min(steps_per_epoch * spec.epochs, max_steps or 10**9)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=spec.lr,
                            weight_decay=spec.weight_decay)
    sched = get_linear_schedule_with_warmup(opt, int(spec.warmup_ratio * total_steps), total_steps)
    use_amp = device.type == "cuda" and spec.amp == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = torch.Generator().manual_seed(seed)

    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    best, best_state, history, step, stale = None, None, [], 0, 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for epoch in range(spec.epochs):
        model.train()
        order = torch.randperm(len(fit), generator=gen)
        micro = [order[i:i + spec.batch_size] for i in range(0, len(order), spec.batch_size)]
        run_loss, n_seen = 0.0, 0
        for j, idx in enumerate(micro):
            enc = encode(tok, [fit_texts[i] for i in idx], spec.max_length, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**enc).logits
            per_ex = F.cross_entropy(logits.float(), y[idx].to(device), reduction="none")
            wb = w[idx].to(device)
            loss = (per_ex * wb).sum() / wb.sum()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} step {step}")
            scaler.scale(loss / spec.grad_accum).backward()
            run_loss, n_seen = run_loss + loss.item() * len(idx), n_seen + len(idx)
            if (j + 1) % spec.grad_accum == 0 or j == len(micro) - 1:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step >= total_steps:
                    break
        dev_m = _dev_metrics(model, tok, class_ids, dev_texts, dev["direction"].tolist(), spec, device)
        rec = {"epoch": epoch + 1, "step": step, "train_loss": run_loss / max(n_seen, 1),
               "dev_macro_f1": dev_m["macro_f1"], "dev_accuracy": dev_m["accuracy"], "dev_loss": dev_m["loss"],
               "elapsed_s": time.perf_counter() - t0}
        history.append(rec)
        log(f"  [{spec.name}] epoch {rec['epoch']} step {step}: train loss {rec['train_loss']:.4f} | "
            f"dev macro-F1 {rec['dev_macro_f1']:.4f} acc {rec['dev_accuracy']:.4f} loss {rec['dev_loss']:.4f}")
        key = (dev_m["macro_f1"], -dev_m["loss"])
        if best is None or key > best:
            best, stale = key, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
                          if k in trainable_names}
            best_epoch = epoch + 1
        else:
            stale += 1
            if stale >= spec.patience:
                log(f"  [{spec.name}] early stop: no dev improvement for {stale} epochs")
                break
        if step >= total_steps:
            break
    train_s = time.perf_counter() - t0
    model.load_state_dict(best_state, strict=False)
    if spec.method == "lora":
        model = model.merge_and_unload()  # plain model: same predict / save / ONNX path as the others
    model.eval()

    info = {
        "spec": asdict(spec), "seed": seed, "weighting": weighting,
        "n_fit": len(fit), "n_dev": len(dev),
        "fit_direction_share": fit["direction"].value_counts(normalize=True).to_dict(),
        "params_total": n_total, "params_trainable": n_trainable,
        "params_trainable_share": n_trainable / n_total,
        "steps": step, "steps_per_epoch": steps_per_epoch, "best_epoch": best_epoch,
        "best_dev": {"macro_f1": best[0], "loss": -best[1]}, "history": history,
        "wall_clock_train_s": train_s,
        "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None,
        "versions": _versions(), "platform": platform.platform(),
    }
    if spec.method == "lora":
        info["lora"] = {"r": spec.lora["r"], "alpha": spec.lora["alpha"], "dropout": spec.lora.get("dropout", 0.0),
                        "target_modules": list(spec.lora["target_modules"]),
                        "also_trained": "classification head (score), full"}
    return model, tok, class_ids, info


def _versions() -> dict:
    import torch
    import transformers

    out = {"torch": torch.__version__, "transformers": transformers.__version__}
    try:
        import peft

        out["peft"] = peft.__version__
    except ImportError:
        pass
    return out
