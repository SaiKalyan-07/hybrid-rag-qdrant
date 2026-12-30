"""Collection schema, checks and upserts, against qdrant-client's in-memory mode."""

import socket
import uuid
from collections.abc import Iterator
from dataclasses import replace

import pytest
from qdrant_client import QdrantClient, models

from hybrid_rag import store
from hybrid_rag.encoders import SparseVector
from hybrid_rag.models import Chunk

NAME = "test_chunks"
SIZE = 4
INFO = store.IndexInfo(
    embedding_model="org/model",
    embedding_revision="a" * 40,
    bm25_model="Qdrant/bm25",
    bm25_revision="b" * 40,
    bm25_avg_len=100.0,
)


def make_chunk(article_id: str = "tcp", index: int = 0, text: str = "Some text.") -> Chunk:
    return Chunk(
        article_id=article_id,
        chunk_index=index,
        title="TCP",
        subject="networking",
        section_titles=("Introduction",),
        text=text,
        embedded_text=f"TCP > Introduction\n\n{text}",
        source_url="https://en.wikipedia.org/w/index.php?title=TCP&oldid=1",
        token_count=10,
    )


def vectors(n: int) -> tuple[list[list[float]], list[SparseVector]]:
    dense = [[1.0, float(i), 0.0, 0.5] for i in range(n)]
    sparse = [SparseVector(indices=[i, 100], values=[1.0, 0.5]) for i in range(n)]
    return dense, sparse


@pytest.fixture
def client() -> Iterator[QdrantClient]:
    c = QdrantClient(":memory:")
    yield c
    c.close()


def write(client: QdrantClient, chunks: list[Chunk], info: store.IndexInfo = INFO) -> None:
    store.upsert_chunks(client, NAME, chunks, *vectors(len(chunks)), info)


def test_point_id_is_a_deterministic_uuid5_of_the_chunk_id() -> None:
    first = store.point_id("tcp#0007")
    assert first == store.point_id("tcp#0007")
    assert first != store.point_id("tcp#0008")
    assert uuid.UUID(first).version == 5


def test_new_collection_has_named_dense_cosine_and_bm25_idf_vectors(
    client: QdrantClient,
) -> None:
    assert store.prepare_collection(client, NAME, SIZE, INFO, rebuild=False) is True
    params = client.get_collection(NAME).config.params
    assert isinstance(params.vectors, dict)
    dense = params.vectors[store.DENSE_VECTOR]
    assert (dense.size, dense.distance) == (SIZE, models.Distance.COSINE)
    assert params.sparse_vectors is not None
    assert params.sparse_vectors[store.SPARSE_VECTOR].modifier == models.Modifier.IDF
    assert store.collection_problems(client, NAME, SIZE) == []


def test_upsert_twice_keeps_one_point_per_chunk(client: QdrantClient) -> None:
    store.prepare_collection(client, NAME, SIZE, INFO, rebuild=False)
    chunks = [make_chunk(index=i) for i in range(3)]
    write(client, chunks)
    write(client, chunks)
    assert store.count_points(client, NAME) == 3


def test_payload_keeps_readable_id_chunk_fields_and_index_info(client: QdrantClient) -> None:
    store.prepare_collection(client, NAME, SIZE, INFO, rebuild=False)
    chunk = make_chunk(index=7)
    write(client, [chunk])
    (point,) = client.retrieve(NAME, [store.point_id("tcp#0007")], with_vectors=True)
    payload = point.payload or {}
    assert payload["chunk_id"] == "tcp#0007"
    for field, value in chunk.model_dump(mode="json").items():
        assert payload[field] == value
    assert payload[store.INDEX_INFO_KEY]["bm25_avg_len"] == 100.0
    assert isinstance(point.vector, dict)
    assert set(point.vector) == {store.DENSE_VECTOR, store.SPARSE_VECTOR}


def test_bm25_vector_is_searchable_with_idf(client: QdrantClient) -> None:
    store.prepare_collection(client, NAME, SIZE, INFO, rebuild=False)
    write(client, [make_chunk(index=i) for i in range(3)])
    hits = client.query_points(
        NAME,
        query=models.SparseVector(indices=[1], values=[1.0]),
        using=store.SPARSE_VECTOR,
        limit=3,
    ).points
    assert [hit.id for hit in hits] == [store.point_id("tcp#0001")]


def test_existing_collection_is_reused_when_it_matches(client: QdrantClient) -> None:
    store.prepare_collection(client, NAME, SIZE, INFO, rebuild=False)
    write(client, [make_chunk()])
    assert store.prepare_collection(client, NAME, SIZE, INFO, rebuild=False) is False
    assert store.count_points(client, NAME) == 1


def test_rebuild_recreates_the_collection(client: QdrantClient) -> None:
    store.prepare_collection(client, NAME, SIZE, INFO, rebuild=False)
    write(client, [make_chunk()])
    assert store.prepare_collection(client, NAME, SIZE, INFO, rebuild=True) is True
    assert store.count_points(client, NAME) == 0


def test_wrong_vector_size_is_reported_with_the_rebuild_hint(client: QdrantClient) -> None:
    store.prepare_collection(client, NAME, SIZE, INFO, rebuild=False)
    with pytest.raises(store.StoreError) as info:
        store.prepare_collection(client, NAME, SIZE + 1, INFO, rebuild=False)
    assert "dense vector size is 4, expected 5" in str(info.value)
    assert "index --rebuild" in str(info.value)


def test_collection_without_idf_or_named_vectors_is_reported(client: QdrantClient) -> None:
    client.create_collection(
        NAME,
        vectors_config=models.VectorParams(size=SIZE, distance=models.Distance.DOT),
        sparse_vectors_config={store.SPARSE_VECTOR: models.SparseVectorParams()},
    )
    problems = store.collection_problems(client, NAME, SIZE)
    assert any("dense vectors are []" in p for p in problems)
    assert "the BM25 sparse vector has no IDF modifier" in problems


def test_points_from_another_model_or_avg_len_are_reported(client: QdrantClient) -> None:
    store.prepare_collection(client, NAME, SIZE, INFO, rebuild=False)
    write(client, [make_chunk()])
    with pytest.raises(store.StoreError, match="indexed with"):
        store.prepare_collection(
            client, NAME, SIZE, replace(INFO, bm25_avg_len=120.0), rebuild=False
        )
    with pytest.raises(store.StoreError, match="indexed with"):
        store.prepare_collection(
            client, NAME, SIZE, replace(INFO, embedding_revision="c" * 40), rebuild=False
        )


def test_delete_other_points_removes_chunks_that_no_longer_exist(client: QdrantClient) -> None:
    store.prepare_collection(client, NAME, SIZE, INFO, rebuild=False)
    chunks = [make_chunk(index=i) for i in range(4)]
    write(client, chunks)
    keep = [store.point_id(c.chunk_id) for c in chunks[:2]]
    assert store.delete_other_points(client, NAME, keep) == 2
    assert store.count_points(client, NAME) == 2


def test_upsert_rejects_mismatched_vector_counts(client: QdrantClient) -> None:
    store.prepare_collection(client, NAME, SIZE, INFO, rebuild=False)
    dense, sparse = vectors(1)
    with pytest.raises(ValueError, match="differ in number"):
        store.upsert_chunks(client, NAME, [make_chunk(), make_chunk(index=1)], dense, sparse, INFO)


@pytest.mark.parametrize(
    ("server", "ok"),
    [("1.21.0", True), ("v1.20.4", True), ("1.22.1", True), ("1.19.0", False), ("2.21.0", False)],
)
def test_server_version_compatibility(server: str, ok: bool) -> None:
    assert store.versions_compatible(server, "1.21") is ok


def test_unreachable_server_gives_a_clear_error() -> None:
    with socket.socket() as sock:  # find a local port nothing listens on
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with pytest.raises(store.StoreError) as info:
        store.connect(url, timeout=2)
    assert f"Qdrant is not reachable at {url}" in str(info.value)
    assert "docker compose up -d" in str(info.value)
