"""Index the corpus into Qdrant: load, chunk, measure BM25's average length, encode, upsert.

The caller builds the chunker and the encoders, so tests run the whole pipeline with
fakes and Qdrant's in-memory mode.

Points of chunks that no longer exist (an article that shrank) are deleted, but only
as the very last step: after the corpus loaded completely, every article listed in the
manifest produced chunks, and every upsert succeeded. Any error before that raises,
so nothing is deleted.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient

from hybrid_rag import store
from hybrid_rag.encoders import DenseEncoder, SparseEncoder
from hybrid_rag.indexing.chunker import Chunker
from hybrid_rag.indexing.loader import load_articles
from hybrid_rag.models import Chunk

log = logging.getLogger(__name__)

AVG_LEN_TOLERANCE = 0.01
"""The configured BM25 average length may differ from the measured one by 1%."""


class IndexingError(Exception):
    """Indexing cannot go ahead with the current corpus or settings."""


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


def check_complete(chunks: Sequence[Chunk], article_ids: Sequence[str]) -> None:
    """Every listed article has chunks, and every chunk belongs to a listed article."""
    if not article_ids:
        raise IndexingError("the corpus lists no articles")
    with_chunks = {chunk.article_id for chunk in chunks}
    missing = [a for a in article_ids if a not in with_chunks]
    if missing:
        raise IndexingError(f"no chunks for article(s): {', '.join(missing)}")
    unknown = sorted(with_chunks - set(article_ids))
    if unknown:
        raise IndexingError(f"chunks for article(s) not in the corpus: {', '.join(unknown)}")
    ids = [chunk.chunk_id for chunk in chunks]
    if len(set(ids)) != len(ids):
        raise IndexingError("chunk IDs are not unique")


def index_chunks(
    client: QdrantClient,
    collection: str,
    chunks: Sequence[Chunk],
    *,
    article_ids: Sequence[str],
    dense: DenseEncoder,
    sparse: SparseEncoder,
    vector_size: int,
    info: store.IndexInfo,
    batch_size: int = 64,
    rebuild: bool = False,
) -> IndexResult:
    """Upsert every chunk, then delete points of chunks that no longer exist, then count.

    `article_ids` lists every article of the corpus; each must have chunks. All checks
    run before the collection is touched.
    """
    started = time.perf_counter()
    check_complete(chunks, article_ids)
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

    # Reached only when every upsert above succeeded.
    keep = [store.point_id(chunk.chunk_id) for chunk in chunks]
    stale = store.delete_other_points(client, collection, keep)
    log.info("deleted %d stale point(s) of chunks that no longer exist", stale)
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


def index_corpus(
    client: QdrantClient,
    collection: str,
    data_dir: Path,
    chunker: Chunker,
    *,
    dense: DenseEncoder,
    sparse: SparseEncoder,
    vector_size: int,
    info: store.IndexInfo,
    batch_size: int = 64,
    rebuild: bool = False,
) -> IndexResult:
    """Load every article in `data_dir/articles.toml`, chunk them all, then index.

    A missing or unlisted article file raises CorpusError before anything is written.
    """
    articles = load_articles(data_dir)
    chunks = chunker.chunk_articles(articles)
    log.info("chunked %d articles into %d chunks", len(articles), len(chunks))
    return index_chunks(
        client,
        collection,
        chunks,
        article_ids=[article.id for article in articles],
        dense=dense,
        sparse=sparse,
        vector_size=vector_size,
        info=info,
        batch_size=batch_size,
        rebuild=rebuild,
    )
