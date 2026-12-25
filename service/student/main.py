"""Minimal HTTP wrapper around the student, used to gate and size its image. Not deployed."""
from __future__ import annotations

import os
from typing import Annotated

from fastapi import FastAPI
from pydantic import BaseModel, Field, StringConstraints

from .model import OnnxStudent

threads = os.environ.get("T2A_NUM_THREADS")
scorer = OnnxStudent(os.environ["T2A_MODEL_DIR"], num_threads=int(threads) if threads else None)
app = FastAPI(title="Text-to-Alpha distilled student")


class ScoreRequest(BaseModel):
    headlines: list[Annotated[str, StringConstraints(min_length=1, max_length=1000)]] = Field(
        min_length=1, max_length=64, description="masked headlines (company names hidden)")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": scorer.name, "variant": scorer.variant, "device": scorer.device}


@app.post("/score")
def score(req: ScoreRequest) -> dict:
    return {"model": scorer.name, "scores": [{"score": float(s)} for s in scorer.scores(req.headlines)]}
