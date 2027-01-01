"""The indexing pipeline with fake encoders and Qdrant's in-memory mode."""

import logging
import zlib
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from hybrid_rag import store
from hybrid_rag.encoders import SparseVector
from hybrid_rag.indexing.chunker import Chunker, ChunkingParams
from hybrid_rag.indexing.loader import CorpusError
from hybrid_rag.indexing.pipeline import (
    IndexingError,
    check_avg_len,
    index_chunks,
    index_corpus,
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


def options(**kwargs: object) -> dict[str, object]:
    defaults: dict[str, object] = {
        "dense": FakeDense(),
        "sparse": FakeSparse(4.0),
        "vector_size": SIZE,
        "info": INFO,
        "batch_size": 4,
    }
    return defaults | kwargs


def run(client: QdrantClient, chunks: list[Chunk], **kwargs: object):
    article_ids = list(dict.fromkeys(c.article_id for c in chunks))
    kwargs.setdefault("article_ids", article_ids)
    return index_chunks(client, NAME, chunks, **options(**kwargs))  # type: ignore[arg-type]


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


# --- Stale-point deletion: only after a complete corpus and successful upserts ---


class FailingDense(FakeDense):
    """Fails on the given call, after the earlier batches were upserted."""

    def __init__(self, fail_on_call: int) -> None:
        super().__init__()
        self.calls = 0
        self.fail_on_call = fail_on_call

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("encoder failed")
        return super().embed_documents(texts)


class FixedLengthSparse(FakeSparse):
    """Every document has BM25 length 4, so any corpus matches avg_len 4."""

    def document_length(self, text: str) -> int:
        return 4


class WordCounter:
    def count(self, text: str) -> int:
        return len(text.split()) + 2


MANIFEST_ENTRY = (
    '[[article]]\nid = "{id}"\ntitle = "{title}"\nsubject = "networking"\nrevision = 1\n'
)


def section(name: str) -> str:
    return f"## {name}\n\n" + " ".join(f"{name.lower()}{i}" for i in range(30)) + ".\n\n"


def write_corpus(data_dir: Path, articles: dict[str, str]) -> None:
    """articles: id -> Markdown; the title is the id in upper case."""
    folder = data_dir / "articles" / "networking"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = "\n".join(MANIFEST_ENTRY.format(id=a, title=a.upper()) for a in articles)
    (data_dir / "articles.toml").write_text(manifest, encoding="utf-8")
    for article_id, text in articles.items():
        (folder / f"{article_id}.md").write_text(text, encoding="utf-8")


def article(title: str, sections: int) -> str:
    return f"# {title}\n\nLead text.\n\n" + "".join(section(f"Part{i}") for i in range(sections))


def index_corpus_dir(client: QdrantClient, data_dir: Path, **kwargs: object):
    chunker = Chunker(WordCounter(), ChunkingParams(merge_min_tokens=0))
    kwargs.setdefault("sparse", FixedLengthSparse(4.0))
    return index_corpus(client, NAME, data_dir, chunker, **options(**kwargs))  # type: ignore[arg-type]


def chunk_ids_in(client: QdrantClient) -> set[str]:
    points, _ = client.scroll(NAME, limit=1000, with_payload=["chunk_id"])
    return {str((p.payload or {})["chunk_id"]) for p in points}


@pytest.fixture
def indexed(client: QdrantClient, tmp_path: Path) -> Path:
    """A two-article corpus, indexed: tcp has 5 chunks (lead + 4 parts), udp has 2."""
    data_dir = tmp_path / "data"
    write_corpus(data_dir, {"tcp": article("TCP", 4), "udp": article("UDP", 1)})
    assert index_corpus_dir(client, data_dir).points == 7
    return data_dir


def test_a_shrunken_article_loses_only_its_removed_chunks(
    client: QdrantClient, indexed: Path, caplog: pytest.LogCaptureFixture
) -> None:
    write_corpus(indexed, {"tcp": article("TCP", 2), "udp": article("UDP", 1)})
    with caplog.at_level(logging.INFO, logger="hybrid_rag.indexing.pipeline"):
        result = index_corpus_dir(client, indexed)
    assert (result.points, result.stale_deleted) == (5, 2)
    assert chunk_ids_in(client) == {"tcp#0000", "tcp#0001", "tcp#0002", "udp#0000", "udp#0001"}
    assert "deleted 2 stale point(s)" in caplog.text


def test_the_deleted_count_is_logged_even_when_it_is_zero(
    client: QdrantClient, indexed: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="hybrid_rag.indexing.pipeline"):
        index_corpus_dir(client, indexed)
    assert "deleted 0 stale point(s)" in caplog.text


def test_a_missing_article_file_deletes_nothing(client: QdrantClient, indexed: Path) -> None:
    (indexed / "articles" / "networking" / "udp.md").unlink()
    with pytest.raises(CorpusError, match="file not found"):
        index_corpus_dir(client, indexed)
    assert store.count_points(client, NAME) == 7


def test_an_article_without_chunks_deletes_nothing(client: QdrantClient, indexed: Path) -> None:
    write_corpus(indexed, {"tcp": article("TCP", 4), "udp": "# UDP\n"})
    with pytest.raises(IndexingError, match="no chunks for article"):
        index_corpus_dir(client, indexed)
    assert store.count_points(client, NAME) == 7


def test_an_empty_corpus_deletes_nothing(client: QdrantClient, indexed: Path) -> None:
    (indexed / "articles.toml").write_text("", encoding="utf-8")
    for path in (indexed / "articles").rglob("*.md"):
        path.unlink()
    with pytest.raises(CorpusError, match="no articles listed"):
        index_corpus_dir(client, indexed)
    with pytest.raises(IndexingError, match="lists no articles"):
        run(client, [], article_ids=[])
    assert store.count_points(client, NAME) == 7


def test_a_failed_upsert_deletes_nothing(client: QdrantClient, indexed: Path) -> None:
    write_corpus(indexed, {"tcp": article("TCP", 2), "udp": article("UDP", 1)})
    # 5 chunks in batches of 2: the second batch fails after the first was written.
    with pytest.raises(RuntimeError, match="encoder failed"):
        index_corpus_dir(client, indexed, dense=FailingDense(fail_on_call=2), batch_size=2)
    assert store.count_points(client, NAME) == 7  # the stale tcp#0003 and tcp#0004 remain


def test_a_failed_qdrant_write_deletes_nothing(
    client: QdrantClient, indexed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_corpus(indexed, {"tcp": article("TCP", 2), "udp": article("UDP", 1)})

    def failing_upsert(*args: object, **kwargs: object) -> None:
        raise ConnectionError("Qdrant went away")

    monkeypatch.setattr(store, "upsert_chunks", failing_upsert)
    deleted: list[object] = []
    monkeypatch.setattr(store, "delete_other_points", lambda *a: deleted.append(a))
    with pytest.raises(ConnectionError):
        index_corpus_dir(client, indexed)
    assert deleted == []
    assert store.count_points(client, NAME) == 7


def test_chunks_of_unlisted_articles_are_rejected(client: QdrantClient) -> None:
    with pytest.raises(IndexingError, match="not in the corpus: udp"):
        run(client, make_chunks(2) + make_chunks(1, article_id="udp"), article_ids=["tcp"])
