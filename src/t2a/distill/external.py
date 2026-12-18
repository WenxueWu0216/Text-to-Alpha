"""Human-labeled sentiment sets for axis 2 of the distillation report.

Both are mapped to the teacher's three classes (negative / neutral / positive):

  Financial PhraseBank, Sentences_AllAgree (Malo et al. 2014; CC BY-NC-SA 3.0):
    2,264 news sentences on which every annotator agreed. Labels are already
    negative / neutral / positive (identity mapping).
    CAVEAT: ProsusAI/finbert was fine-tuned on PhraseBank, so FinBERT, and the FinBERT
    student that starts from it, are scored on data they were trained on.

  zeroshot/twitter-financial-news-sentiment, sent_valid.csv (MIT): 2,388 finance tweets,
    annotated Bearish / Bullish / Neutral. Mapping: 0 Bearish -> negative,
    1 Bullish -> positive, 2 Neutral -> neutral (from the dataset card). FinBERT was not
    trained on it.

Inputs are shaped like the students' training text: each sentence goes through
student_text(sentence, "") (headline slot, no lead). Tweets also get their URLs removed and
cashtags ($AAPL) replaced by "the Company", the same placeholder the teacher prompt used;
company names inside the text cannot be masked without a tagged ticker and are left as is.
Baselines (FinBERT) get the plain cleaned sentence, as they would in production.
"""
from __future__ import annotations

import re
import zipfile

import pandas as pd

from t2a.distill.dataset import CLASSES

PHRASEBANK_LABELS = {"negative": "negative", "neutral": "neutral", "positive": "positive"}
TWITTER_LABELS = {0: "negative", 1: "positive", 2: "neutral"}  # Bearish, Bullish, Neutral
assert set(PHRASEBANK_LABELS.values()) == set(TWITTER_LABELS.values()) == set(CLASSES)

_URL = re.compile(r"https?://\S+")
_CASHTAG = re.compile(r"\$[A-Za-z][A-Za-z.]{0,5}\b")
_WS = re.compile(r"\s+")


def parse_phrasebank(lines: list[str]) -> pd.DataFrame:
    rows = []
    for i, line in enumerate(x for x in lines if x.strip()):
        text, lab = line.rsplit("@", 1)
        rows.append({"id": f"pb{i:05d}", "text": text.strip(), "label": PHRASEBANK_LABELS[lab.strip()]})
    return pd.DataFrame(rows)


def clean_tweet(text: str) -> str:
    text = _CASHTAG.sub("the Company", _URL.sub("", text))
    return _WS.sub(" ", text).strip(" -:")


def parse_twitter(df: pd.DataFrame) -> pd.DataFrame:
    unknown = set(df["label"]) - set(TWITTER_LABELS)
    if unknown:
        raise ValueError(f"unexpected twitter labels {unknown}")
    return pd.DataFrame({"id": [f"tw{i:05d}" for i in range(len(df))],
                         "text": [clean_tweet(t) for t in df["text"]],
                         "label": df["label"].map(TWITTER_LABELS).to_numpy()})


def load_external(name: str, spec: dict, cache_dir) -> pd.DataFrame:
    """Download (pinned revision) and parse one external set. Needs network + huggingface_hub."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(spec["repo"], spec["file"], repo_type="dataset", revision=spec["revision"],
                           cache_dir=str(cache_dir))
    if name == "phrasebank":
        with zipfile.ZipFile(path) as z:
            return parse_phrasebank(z.read(spec["member"]).decode("latin-1").splitlines())
    if name == "twitter":
        return parse_twitter(pd.read_csv(path))
    raise ValueError(name)
