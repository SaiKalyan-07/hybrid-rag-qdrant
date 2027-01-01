"""FastEmbed's real BM25, loaded offline from a temporary folder with a tiny stopword list."""

from pathlib import Path

import pytest

from hybrid_rag.embedding_models import BM25
from hybrid_rag.encoders import FastEmbedBm25Encoder

STOPWORDS = ["the", "and", "are", "a", "of"]
TEXT = (
    "The cats are running, and the cat runs! Databases: databases? Index (of) a B-tree; " + "x" * 41
)


@pytest.fixture
def encoder(tmp_path: Path) -> FastEmbedBm25Encoder:
    (tmp_path / "english.txt").write_text("\n".join(STOPWORDS), encoding="utf-8")
    return FastEmbedBm25Encoder(BM25, tmp_path, avg_len=5.0)


def test_document_length_drops_stopwords_punctuation_and_overlong_tokens(
    encoder: FastEmbedBm25Encoder,
) -> None:
    # Kept: cats running cat runs Databases databases Index B tree (the 41 x's are too long).
    assert encoder.document_length(TEXT) == 9
    assert encoder.document_length("the and of") == 0


def test_document_length_is_the_length_fastembed_weights_use(
    encoder: FastEmbedBm25Encoder,
) -> None:
    """Invert FastEmbed's term weights; their frequencies must sum to our length."""
    k, b, avg_len = BM25.k, BM25.b, encoder.avg_len
    doc_len = encoder.document_length(TEXT)
    norm = k * (1 - b + b * doc_len / avg_len)
    (vector,) = encoder.embed_documents([TEXT])
    frequencies = [v * norm / (k + 1 - v) for v in vector.values]
    assert all(f == pytest.approx(round(f)) for f in frequencies)
    assert round(sum(frequencies)) == doc_len
    assert sorted(round(f) for f in frequencies) == [1, 1, 1, 2, 2, 2]


def test_public_token_count_is_not_the_bm25_length(encoder: FastEmbedBm25Encoder) -> None:
    # Bm25.token_count counts stopwords and overlong tokens too; it must not set avg_len.
    assert encoder._model.token_count(TEXT) > encoder.document_length(TEXT)


def test_documents_are_encoded_independently_and_in_order(
    encoder: FastEmbedBm25Encoder,
) -> None:
    first, second = encoder.embed_documents(["cat cat", "database"])
    assert first.indices != second.indices
    assert len(first.indices) == 1
    assert len(second.indices) == 1
    assert all(isinstance(i, int) and i >= 0 for i in first.indices + second.indices)


def test_longer_documents_get_lower_weights(encoder: FastEmbedBm25Encoder) -> None:
    short, long = encoder.embed_documents(["cat", "cat dog bird fish"])
    assert long.values[long.indices.index(short.indices[0])] < short.values[0]
