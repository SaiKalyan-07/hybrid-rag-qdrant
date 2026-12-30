"""The indexing pipeline with fake encoders and Qdrant's in-memory mode."""

import zlib
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import replace

import pytest
from qdrant_client import QdrantClient

from hybrid_rag import store
from hybrid_rag.encoders import SparseVector
from hybrid_rag.indexing.pipeline import (
    IndexingError,
    check_avg_len,
    index_chunks,
    measure_avg_len,
)
from hybrid_rag.models import Chunk

NAME = "test_chunks"
SIZE = 3


class FakeDense:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.seen += texts
        return [[1.0, float(len(t)), float(zlib.crc32(t.encode()) % 7)] for t in texts]


class FakeSparse:
    """Words split on spaces; the length is the number of words."""

    def __init__(self, avg_len: float) -> None:
        self.avg_len = avg_len

    def document_length(self, text: str) -> int:
        return len(text.split())

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        result = []
        for text in texts:
            counts = Counter(zlib.crc32(w.encode()) for w in text.split())
            result.append(SparseVector(list(counts), [float(c) for c in counts.values()]))
        return result


def make_chunks(n: int, article_id: str = "tcp") -> list[Chunk]:
    # embedded_text has 4 words: "TCP", ">", "Introduction" and "wordN".
    return [
        Chunk(
            article_id=article_id,
            chunk_index=i,
            title="TCP",
            subject="networking",
            section_titles=("Introduction",),
            text=f"word{i}",
            embedded_text=f"TCP > Introduction\n\nword{i}",
            source_url="https://en.wikipedia.org/w/index.php?title=TCP&oldid=1",
            token_count=8,
        )
        for i in range(n)
    ]


INFO = store.IndexInfo(
    embedding_model="org/model",
    embedding_revision="a" * 40,
    bm25_model="Qdrant/bm25",
    bm25_revision="b" * 40,
    bm25_avg_len=4.0,
)


@pytest.fixture
def client() -> Iterator[QdrantClient]:
    c = QdrantClient(":memory:")
    yield c
    c.close()


def run(client: QdrantClient, chunks: list[Chunk], **kwargs: object):
    options: dict[str, object] = {
        "dense": FakeDense(),
        "sparse": FakeSparse(4.0),
        "vector_size": SIZE,
        "info": INFO,
        "batch_size": 4,
    }
    options.update(kwargs)
    return index_chunks(client, NAME, chunks, **options)  # type: ignore[arg-type]


def test_indexing_twice_gives_the_same_point_count(client: QdrantClient) -> None:
    chunks = make_chunks(10)
    first = run(client, chunks)
    second = run(client, chunks)
    assert (first.points, second.points) == (10, 10)
    assert (first.created, second.created) == (True, False)
    assert first.measured_avg_len == 4.0


def test_embedded_text_is_encoded_without_any_prefix(client: QdrantClient) -> None:
    dense = FakeDense()
    chunks = make_chunks(5)
    run(client, chunks, dense=dense)
    assert dense.seen == [c.embedded_text for c in chunks]


def test_points_of_removed_chunks_are_deleted(client: QdrantClient) -> None:
    run(client, make_chunks(6))
    result = run(client, make_chunks(4))
    assert (result.points, result.stale_deleted) == (4, 2)


def test_rebuild_starts_from_an_empty_collection(client: QdrantClient) -> None:
    run(client, make_chunks(6))
    result = run(client, make_chunks(6), rebuild=True)
    assert result.created is True
    assert (result.points, result.stale_deleted) == (6, 0)


def test_wrong_avg_len_stops_before_anything_is_written(client: QdrantClient) -> None:
    with pytest.raises(IndexingError) as info:
        run(client, make_chunks(3), sparse=FakeSparse(5.0), info=replace(INFO, bm25_avg_len=5.0))
    assert "HYBRID_RAG_BM25_AVG_LEN=4.00" in str(info.value)
    assert not client.collection_exists(NAME)


def test_changed_avg_len_needs_a_rebuild(client: QdrantClient) -> None:
    run(client, make_chunks(3))
    chunks = [
        c.model_copy(update={"embedded_text": c.embedded_text + " more"}) for c in make_chunks(3)
    ]
    new = {"sparse": FakeSparse(5.0), "info": replace(INFO, bm25_avg_len=5.0)}
    with pytest.raises(store.StoreError, match="index --rebuild"):
        run(client, chunks, **new)
    assert run(client, chunks, rebuild=True, **new).points == 3


def test_duplicate_chunk_ids_are_rejected(client: QdrantClient) -> None:
    with pytest.raises(IndexingError, match="not unique"):
        run(client, make_chunks(2) + make_chunks(1))


def test_measure_and_check_avg_len() -> None:
    assert measure_avg_len(make_chunks(3), lambda text: len(text.split())) == 4.0
    check_avg_len(100.0, 100.9)  # within 1%
    with pytest.raises(IndexingError):
        check_avg_len(100.0, 101.5)
    with pytest.raises(IndexingError, match="no chunks"):
        measure_avg_len([], len)
