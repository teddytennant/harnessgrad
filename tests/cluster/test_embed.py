import importlib.util
import math
from collections.abc import Sequence

import pytest

from harnessgrad.cluster.embed import (
    Embedder,
    HashingEmbedder,
    SentenceTransformerEmbedder,
    cosine,
    tokenize,
)


def test_protocol_is_satisfied() -> None:
    assert isinstance(HashingEmbedder(), Embedder)


def test_embedding_is_deterministic() -> None:
    a = HashingEmbedder().embed(["the tool was not selected"])
    b = HashingEmbedder().embed(["the tool was not selected"])
    assert a == b


def test_vectors_are_unit_length() -> None:
    for vec in HashingEmbedder(dim=64).embed(["one", "two words here", "x"]):
        assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, rel_tol=1e-9)


def test_empty_text_gives_a_zero_vector() -> None:
    (vec,) = HashingEmbedder(dim=32).embed([""])
    assert not any(vec)


def test_near_duplicates_beat_unrelated_text() -> None:
    embedder = HashingEmbedder()
    same, near, other = embedder.embed(
        [
            "nothing in scope on the model_call provided 'select:lookup_reservation'",
            "nothing in scope on the model_call provided 'select:change_flight'",
            "personal data left the tool layer unmasked",
        ]
    )
    assert cosine(same, near) > cosine(same, other)


def test_dim_floor_is_enforced() -> None:
    with pytest.raises(ValueError):
        HashingEmbedder(dim=4)


def test_cosine_of_orthogonal_and_zero_vectors() -> None:
    assert cosine([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine([0.0, 0.0], [0.0, 1.0]) == 0.0


def test_tokenize_keeps_component_and_capability_ids() -> None:
    assert "select:lookup_reservation" in tokenize("needed 'select:lookup_reservation' here")


class _FakeModel:
    """Stands in for a SentenceTransformer. No weights, no network."""

    def get_sentence_embedding_dimension(self) -> int:
        return 2

    def encode(self, texts: Sequence[str], normalize_embeddings: bool = False) -> list[list[float]]:
        return [[float(len(t)), 1.0] for t in texts]


def test_sentence_transformer_wrapper_uses_an_injected_model() -> None:
    embedder = SentenceTransformerEmbedder(model=_FakeModel())
    assert isinstance(embedder, Embedder)
    assert embedder.dim == 2
    assert embedder.embed(["abc"]) == [[3.0, 1.0]]


@pytest.mark.skipif(
    importlib.util.find_spec("sentence_transformers") is not None,
    reason="the [embed] extra is installed, so the missing dependency path cannot run",
)
def test_missing_extra_says_which_extra_to_install() -> None:
    with pytest.raises(ImportError, match="embed"):
        SentenceTransformerEmbedder()
