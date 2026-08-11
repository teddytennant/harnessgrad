"""Embedding behind a protocol.

The only hard rule here is that nothing in this module reaches the network by
default. `sentence-transformers` lives behind the `[embed]` extra and is
imported lazily, so a core install and every test run use `HashingEmbedder`.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from itertools import pairwise
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "DEFAULT_DIM",
    "Embedder",
    "HashingEmbedder",
    "SentenceTransformerEmbedder",
    "cosine",
    "tokenize",
]

DEFAULT_DIM = 256

_TOKEN = re.compile(r"[a-z0-9][a-z0-9_:.\-]*")


@runtime_checkable
class Embedder(Protocol):
    """Text to unit vectors. Injectable so a test never downloads a checkpoint."""

    @property
    def dim(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    num = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return num / (na * nb)


def _bucket(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
    index = int.from_bytes(digest[:4], "big") % dim
    sign = 1.0 if digest[4] & 1 else -1.0
    return index, sign


class HashingEmbedder:
    """Signed hashing of unigrams and adjacent bigrams, L2 normalized.

    This is not a semantic model and does not pretend to be one. It gives the
    pipeline a real vector space with no download, and it makes the clustering
    tests assert on clustering behaviour rather than on whatever a checkpoint
    happens to do this month. Swap in `SentenceTransformerEmbedder` in a
    deployment that wants paraphrase sensitivity.
    """

    def __init__(self, dim: int = DEFAULT_DIM) -> None:
        if dim < 8:
            raise ValueError("dim must be at least 8")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = tokenize(text)
        grams = tokens + [f"{a}_{b}" for a, b in pairwise(tokens)]
        for gram in grams:
            index, sign = _bucket(gram, self._dim)
            vec[index] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [v / norm for v in vec]


class SentenceTransformerEmbedder:
    """The real embedder. Requires the `[embed]` extra, which drags torch in.

    Pass `model=` to hand in an already loaded model; the default path
    constructs one by name, which will fetch weights on first use. Never
    construct this in a test.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", *, model: Any = None) -> None:
        if model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - depends on the extra
                raise ImportError(
                    "sentence-transformers is not installed. Install the [embed] extra "
                    "or pass a different Embedder."
                ) from exc
            model = SentenceTransformer(model_name)
        self._model = model
        self.model_name = model_name

    @property
    def dim(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        encoded = self._model.encode(list(texts), normalize_embeddings=True)
        return [[float(x) for x in row] for row in encoded]
