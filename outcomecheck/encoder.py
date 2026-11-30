"""A compact supervised biomedical encoder with two separately trained heads."""
from __future__ import annotations

import hashlib
import shutil
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import torch
from tokenizers import BertWordPieceTokenizer
from torch import nn

REVISION = "e1354b7a3a09615f6aba48dfad4b7a613eef7062"
UPSTREAM = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
HASHES = {
    "pytorch_model.bin": "ad7bbb66376cfd6b2db3447192b034efe016337cbef135c35c411fd61b13c193",
    "vocab.txt": "79489a52be45e6fa033521e8ce8e4f62aedc0a742ee2aa6fc04667e5b0b1454d",
}
LABELS = ("significantly decreased", "no significant difference", "significantly increased")
WIDTH = 64
TEXT_LENGTH = 96
FIELD_LENGTH = 32


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare_weights(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in HASHES.items():
        path = folder / name
        if path.is_file() and digest(path) == expected:
            continue
        tmp = path.with_suffix(".part")
        with urlopen(f"https://huggingface.co/{UPSTREAM}/resolve/{REVISION}/{name}", timeout=120) as response, tmp.open("wb") as target:
            shutil.copyfileobj(response, target)
        if digest(tmp) != expected:
            raise ValueError(f"Checksum mismatch for upstream {name}")
        tmp.replace(path)
    return folder


def initialize_vectors(folder):
    state = torch.load(folder/"pytorch_model.bin", weights_only=True, map_location="cpu")
    embeddings = state["bert.embeddings.word_embeddings.weight"].float()
    del state
    centered = embeddings - embeddings.mean(0)
    # Deterministic PCA of the published biomedical WordPiece vocabulary.
    _, axes = torch.linalg.eigh(centered.T @ centered)
    vectors = centered @ axes[:, -WIDTH:]
    vectors = vectors / vectors.std(0).clamp_min(1e-6)
    vectors[0].zero_()
    return vectors


class TokenBatcher:
    def __init__(self, vocab):
        self.tokenizer = BertWordPieceTokenizer(str(vocab), lowercase=True)

    @lru_cache(maxsize=40000)
    def ids(self, text, length):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) > length:
            # Keep both clause boundaries; between-arm estimates often close a sentence.
            keep = length * 2 // 3
            ids = ids[:keep] + ids[-(length-keep):]
        return ids + [0] * (length - len(ids))

    def fields(self, q):
        return [self.ids(q[k], FIELD_LENGTH) for k in ("outcome", "intervention", "comparator")]


class BiomedicalEncoder(nn.Module):
    def __init__(self, vocabulary_size):
        super().__init__()
        self.embeddings = nn.Embedding(vocabulary_size, WIDTH, padding_idx=0)
        self.context = nn.Conv1d(WIDTH, WIDTH, kernel_size=3, padding=1)
        self.normalization = nn.LayerNorm(WIDTH)
        self.joint = nn.Sequential(nn.Linear(WIDTH*7+8, 112), nn.GELU(), nn.Dropout(0.15))
        self.relevance = nn.Linear(112, 1)
        self.effect = nn.Linear(112, len(LABELS))

    def encode(self, ids):
        embeddings = self.embeddings(ids)
        contextual = torch.tanh(self.context(embeddings.transpose(1,2)).transpose(1,2))
        return self.normalization(embeddings + contextual)

    def forward(self, fields, passage, features):
        field_mask = fields.ne(0).unsqueeze(-1)
        field_tokens = self.encode(fields.flatten(0,1)).reshape(*fields.shape, WIDTH)
        pooled_fields = (field_tokens * field_mask).sum(2) / field_mask.sum(2).clamp_min(1)
        outcome, intervention, comparator = pooled_fields.unbind(1)
        encoded = self.encode(passage)
        mask = passage.ne(0)
        mean = (encoded * mask.unsqueeze(-1)).sum(1) / mask.sum(1,keepdim=True).clamp_min(1)
        attention = (encoded * outcome.unsqueeze(1)).sum(-1) / WIDTH**0.5
        weights = torch.softmax(attention.masked_fill(~mask,-1e4), dim=1)
        attended = (encoded * weights.unsqueeze(-1)).sum(1)
        joint = self.joint(torch.cat((outcome,intervention,comparator,mean,attended,
                                       outcome*attended,(intervention-comparator)*mean,features), dim=1))
        return self.relevance(joint).squeeze(-1), self.effect(joint)
