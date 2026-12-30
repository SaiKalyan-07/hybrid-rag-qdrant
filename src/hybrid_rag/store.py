"""The Qdrant collection: one point per chunk, with a dense and a BM25 sparse vector.

Schema:
- named dense vector `dense`: size from the embedding model, cosine distance;
- named sparse vector `bm25`: IDF modifier, so Qdrant supplies the IDF part of BM25;
- point ID: UUIDv5 of the chunk ID, so re-indexing overwrites instead of duplicating;
- payload: every chunk field (the readable `chunk_id` included) plus `index_info`,
  the embedding model, its revision and the BM25 parameters the vectors were made with.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

from qdrant_client import QdrantClient, models

from hybrid_rag.encoders import SparseVector
from hybrid_rag.models import Chunk

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "bm25"
INDEX_INFO_KEY = "index_info"
CHUNK_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "hybrid-rag:chunk")
CLIENT_VERSION = "1.21"
"""Major.minor of the pinned qdrant-client; the server may differ by one minor version."""


class StoreError(Exception):
    """Qdrant is unreachable, or the collection does not match the settings."""


@dataclass(frozen=True)
class IndexInfo:
    """What the stored vectors depend on, beyond the collection's vector config."""

    embedding_model: str
    embedding_revision: str
    bm25_model: str
    bm25_revision: str
    bm25_avg_len: float


def point_id(chunk_id: str) -> str:
    """Deterministic UUIDv5 for a chunk ID such as 'tcp#0007'."""
    return str(uuid.uuid5(CHUNK_ID_NAMESPACE, chunk_id))


def connect(url: str, api_key: str | None = None, timeout: int = 10) -> QdrantClient:
    """Connect to a Qdrant server, or raise StoreError saying how to start it."""
    client = QdrantClient(url=url, api_key=api_key, timeout=timeout, check_compatibility=False)
    try:
        version = client.info().version
    except Exception as exc:
        client.close()
        raise StoreError(
            f"Qdrant is not reachable at {url} ({type(exc).__name__}). "
            "Start the local server with `docker compose up -d`, or set HYBRID_RAG_QDRANT_URL."
        ) from None
    if not versions_compatible(version, CLIENT_VERSION):
        client.close()
        raise StoreError(
            f"Qdrant server {version} at {url} does not work with qdrant-client "
            f"{CLIENT_VERSION}.x (the minor versions may differ by at most one). "
            "Use the image pinned in docker-compose.yml."
        )
    return client


def versions_compatible(server: str, client: str) -> bool:
    """qdrant-client's rule: same major version, minor versions at most one apart."""
    try:
        s_major, s_minor = (int(p) for p in server.lstrip("v").split(".")[:2])
        c_major, c_minor = (int(p) for p in client.split(".")[:2])
    except ValueError:
        return False
    return s_major == c_major and abs(s_minor - c_minor) <= 1


def collection_problems(client: QdrantClient, name: str, vector_size: int) -> list[str]:
    """Differences between the existing collection `name` and the expected schema."""
    params = client.get_collection(name).config.params
    problems = []
    dense = params.vectors if isinstance(params.vectors, dict) else {}
    if set(dense) != {DENSE_VECTOR}:
        problems.append(f"dense vectors are {sorted(dense)}, expected [{DENSE_VECTOR!r}]")
    else:
        vector = dense[DENSE_VECTOR]
        if vector.size != vector_size:
            problems.append(f"dense vector size is {vector.size}, expected {vector_size}")
        if vector.distance != models.Distance.COSINE:
            problems.append(f"dense distance is {vector.distance.value}, expected Cosine")
    sparse = params.sparse_vectors or {}
    if set(sparse) != {SPARSE_VECTOR}:
        problems.append(f"sparse vectors are {sorted(sparse)}, expected [{SPARSE_VECTOR!r}]")
    elif sparse[SPARSE_VECTOR].modifier != models.Modifier.IDF:
        problems.append("the BM25 sparse vector has no IDF modifier")
    return problems


def stored_index_info(client: QdrantClient, name: str) -> dict[str, object] | None:
    """The index_info payload of any one point, or None for an empty collection."""
    points, _ = client.scroll(name, limit=1, with_payload=[INDEX_INFO_KEY], with_vectors=False)
    if not points:
        return None
    payload = points[0].payload or {}
    info = payload.get(INDEX_INFO_KEY)
    return info if isinstance(info, dict) else {}


def prepare_collection(
    client: QdrantClient, name: str, vector_size: int, info: IndexInfo, rebuild: bool
) -> bool:
    """Create the collection if needed (always, with `rebuild`). Returns True if created.

    An existing collection must have the expected schema, and its points must come
    from the same models and BM25 parameters; otherwise StoreError suggests --rebuild.
    """
    exists = client.collection_exists(name)
    if exists and not rebuild:
        problems = collection_problems(client, name, vector_size)
        stored = stored_index_info(client, name)
        if stored is not None and stored != asdict(info):
            problems.append(f"its points were indexed with {stored}, now {asdict(info)}")
        if problems:
            raise StoreError(
                f"collection {name!r} does not match the settings:\n"
                + "\n".join(f"  - {p}" for p in problems)
                + "\nRun `hybrid-rag index --rebuild` to recreate it."
            )
        return False
    if exists:
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={
            DENSE_VECTOR: models.VectorParams(size=vector_size, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )
    return True


def chunk_payload(chunk: Chunk, info: IndexInfo) -> dict[str, object]:
    return {**chunk.model_dump(mode="json"), INDEX_INFO_KEY: asdict(info)}


def upsert_chunks(
    client: QdrantClient,
    name: str,
    chunks: Sequence[Chunk],
    dense: Sequence[Sequence[float]],
    sparse: Sequence[SparseVector],
    info: IndexInfo,
) -> None:
    """Write one batch of chunks with their vectors, and wait until it is stored."""
    if not len(chunks) == len(dense) == len(sparse):
        raise ValueError("chunks, dense and sparse vectors differ in number")
    points = [
        models.PointStruct(
            id=point_id(chunk.chunk_id),
            vector={
                DENSE_VECTOR: list(vector),
                SPARSE_VECTOR: models.SparseVector(indices=bm25.indices, values=bm25.values),
            },
            payload=chunk_payload(chunk, info),
        )
        for chunk, vector, bm25 in zip(chunks, dense, sparse, strict=True)
    ]
    client.upsert(name, points=points, wait=True)


def delete_other_points(client: QdrantClient, name: str, keep: Iterable[str]) -> int:
    """Delete every point whose ID is not in `keep` (chunks that no longer exist)."""
    keep_ids = set(keep)
    stale: list[models.ExtendedPointId] = []
    offset = None
    while True:
        points, offset = client.scroll(
            name, limit=1000, offset=offset, with_payload=False, with_vectors=False
        )
        stale += [p.id for p in points if str(p.id) not in keep_ids]
        if offset is None:
            break
    if stale:
        client.delete(name, points_selector=models.PointIdsList(points=stale), wait=True)
    return len(stale)


def count_points(client: QdrantClient, name: str) -> int:
    return client.count(name, exact=True).count
