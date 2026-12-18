"""Tiny, randomly initialised stand-ins for the three student architectures.

They are built from a config with a word-level tokenizer trained on the given texts, so the
smoke run and CI exercise the real code paths (BERT head kept, DeBERTa-v2, Qwen2 + LoRA,
merge, ONNX export) on CPU in seconds, with no download.
"""
from __future__ import annotations

ARCHS = ("bert", "deberta", "qwen2")


def tiny_tokenizer(texts: list[str]):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.train_from_iterator(texts, trainers.WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"]))
    specials = [(t, tok.token_to_id(t)) for t in ("[CLS]", "[SEP]")]
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=specials)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]",
                                   cls_token="[CLS]", sep_token="[SEP]",
                                   model_input_names=["input_ids", "attention_mask"])
    return fast


def tiny_model(arch: str, tok, id2label: dict[int, str], seed: int = 0):
    import torch
    from transformers import (
        BertConfig,
        BertForSequenceClassification,
        DebertaV2Config,
        DebertaV2ForSequenceClassification,
        Qwen2Config,
        Qwen2ForSequenceClassification,
    )

    torch.manual_seed(seed)
    common = dict(vocab_size=len(tok), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                  intermediate_size=32, max_position_embeddings=512, num_labels=len(id2label),
                  id2label=id2label, label2id={v: k for k, v in id2label.items()},
                  pad_token_id=tok.pad_token_id)
    if arch == "bert":
        return BertForSequenceClassification(BertConfig(**common))
    if arch == "deberta":
        return DebertaV2ForSequenceClassification(DebertaV2Config(**common, pooler_hidden_size=16,
                                                                  relative_attention=True, position_buckets=32,
                                                                  pos_att_type=["p2c", "c2p"]))
    if arch == "qwen2":
        return Qwen2ForSequenceClassification(Qwen2Config(**common, num_key_value_heads=1,
                                                          tie_word_embeddings=False))
    raise ValueError(f"unknown tiny arch {arch!r}; expected one of {ARCHS}")
