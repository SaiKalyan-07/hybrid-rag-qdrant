"""Index chunks into Qdrant: measure BM25's average length, encode, upsert.

The caller loads the articles, chunks them and builds the encoders; this module only
needs a client, the chunks and two encoders, so tests run it with fakes and Qdrant's
in-memory mode.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from qdrant_client import QdrantClient

from hybrid_rag import store
from hybrid_rag.encoders import DenseEncoder, SparseEncoder
from hybrid_rag.models import Chunk

log = logging.getLogger(__name__)

AVG_LEN_TOLERANCE = 0.01
"""The configured BM25 average length may differ from the measured one by 1%."""


class IndexingError(Exception):
    """Indexing cannot go ahead with the current settings."""


@dataclass(frozen=True)
class IndexResult:
    chunks: int
    points: int
    stale_deleted: int
    created: bool
    measured_avg_len: float
    seconds: float


def measure_avg_len(chunks: Sequence[Chunk], length: Callable[[str], int]) -> float:
    """Mean BM25 length of the text that is encoded (each chunk's embedded_text)."""
    if not chunks:
        raise IndexingError("no chunks to index")
    return sum(length(chunk.embedded_text) for chunk in chunks) / len(chunks)


def check_avg_len(measured: float, configured: float) -> None:
    if abs(measured - configured) > AVG_LEN_TOLERANCE * measured:
        raise IndexingError(
            f"HYBRID_RAG_BM25_AVG_LEN is {configured:g}, but the chunks measure "
            f"{measured:.2f} BM25 tokens on average. Set HYBRID_RAG_BM25_AVG_LEN={measured:.2f} "
            "(or remove it to use the default) and run the index again."
        )


def index_chunks(
    client: QdrantClient,
    collection: str,
    chunks: Sequence[Chunk],
    *,
    dense: DenseEncoder,
    sparse: SparseEncoder,
    vector_size: int,
    info: store.IndexInfo,
    batch_size: int = 64,
    rebuild: bool = False,
) -> IndexResult:
    """Upsert every chunk, delete points of chunks that no longer exist, count."""
    started = time.perf_counter()
    ids = [chunk.chunk_id for chunk in chunks]
    if len(set(ids)) != len(ids):
        raise IndexingError("chunk IDs are not unique")
    measured = measure_avg_len(chunks, sparse.document_length)
    check_avg_len(measured, sparse.avg_len)
    if info.bm25_avg_len != sparse.avg_len:
        raise IndexingError("index info and the BM25 encoder use different average lengths")

    created = store.prepare_collection(client, collection, vector_size, info, rebuild)
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [chunk.embedded_text for chunk in batch]
        store.upsert_chunks(
            client,
            collection,
            batch,
            dense.embed_documents(texts),
            sparse.embed_documents(texts),
            info,
        )
        log.info("indexed %d/%d chunks", start + len(batch), len(chunks))
    stale = store.delete_other_points(client, collection, (store.point_id(i) for i in ids))
    points = store.count_points(client, collection)
    if points != len(chunks):
        raise IndexingError(f"collection holds {points} points after indexing {len(chunks)}")
    return IndexResult(
        chunks=len(chunks),
        points=points,
        stale_deleted=stale,
        created=created,
        measured_avg_len=measured,
        seconds=time.perf_counter() - started,
    )
