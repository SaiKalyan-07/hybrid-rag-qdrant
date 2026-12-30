"""Command line: `hybrid-rag download-models` and `hybrid-rag index [--rebuild]`."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Annotated

import typer

from hybrid_rag.config import ConfigError, Settings, load_settings
from hybrid_rag.embedding_models import BM25, EmbeddingModelSpec
from hybrid_rag.logging_setup import configure_logging

# huggingface_hub reads these when it is first imported, which happens after this.
# No usage telemetry: without this, its first Hub request also fetches a list of AI
# agent tools and adds the detected one to the User-Agent header.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Cited question answering over Wikipedia computer science articles.",
)
log = logging.getLogger("hybrid_rag")

DEFAULT_DATA_DIR = Path("data")


def _fail(message: str) -> typer.Exit:
    typer.secho(f"Error: {message}", err=True, fg=typer.colors.RED)
    return typer.Exit(code=1)


def _settings() -> Settings:
    try:
        settings = load_settings()
    except ConfigError as exc:
        raise _fail(str(exc)) from None
    configure_logging(settings)
    return settings


@app.command("download-models")
def download_models() -> None:
    """Download the pinned model files from Hugging Face and verify their hashes."""
    from hybrid_rag.model_files import ModelFileError, download_model_files

    settings = _settings()
    for model in (settings.embedding_spec, BM25):
        typer.echo(f"{model.hf_repo} @ {model.revision}")
        try:
            folder = download_model_files(model, settings.model_cache_dir)
        except ModelFileError as exc:
            raise _fail(str(exc)) from None
        typer.echo(f"  verified {len(model.files)} file(s) in {folder}")


@app.command()
def index(
    rebuild: Annotated[
        bool, typer.Option("--rebuild", help="Delete and recreate the collection first.")
    ] = False,
    data_dir: Annotated[
        Path, typer.Option(help="Folder with articles.toml and the article files.")
    ] = DEFAULT_DATA_DIR,
) -> None:
    """Chunk the corpus, encode every chunk and upsert it into Qdrant."""
    # Indexing reads only verified local model files; any Hub access is a bug.
    os.environ["HF_HUB_OFFLINE"] = "1"
    from hybrid_rag.encoders import FastEmbedBm25Encoder, FastEmbedDenseEncoder
    from hybrid_rag.indexing.chunker import Chunker, ChunkingError, ChunkingParams
    from hybrid_rag.indexing.loader import CorpusError, load_articles
    from hybrid_rag.indexing.pipeline import IndexingError, index_chunks
    from hybrid_rag.indexing.tokens import HFTokenCounter
    from hybrid_rag.model_files import ModelFileError, verified_model_dir
    from hybrid_rag.store import IndexInfo, StoreError, connect

    settings = _settings()
    spec: EmbeddingModelSpec = settings.embedding_spec
    started = time.perf_counter()
    try:
        api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
        client = connect(settings.qdrant_url, api_key)
        dense_dir = verified_model_dir(spec, settings.model_cache_dir)
        bm25_dir = verified_model_dir(BM25, settings.model_cache_dir)

        counter = HFTokenCounter(dense_dir / spec.tokenizer_file)
        chunks = Chunker(counter, ChunkingParams.from_settings(settings)).chunk_articles(
            load_articles(data_dir)
        )
        log.info("chunked the corpus into %d chunks", len(chunks))

        sparse = FastEmbedBm25Encoder(BM25, bm25_dir, settings.bm25_avg_len)
        dense = FastEmbedDenseEncoder(spec, dense_dir)
        info = IndexInfo(
            embedding_model=spec.name,
            embedding_revision=spec.revision,
            bm25_model=BM25.name,
            bm25_revision=BM25.revision,
            bm25_avg_len=settings.bm25_avg_len,
        )
        result = index_chunks(
            client,
            settings.qdrant_collection,
            chunks,
            dense=dense,
            sparse=sparse,
            vector_size=spec.vector_size,
            info=info,
            batch_size=settings.index_batch_size,
            rebuild=rebuild,
        )
    except (
        StoreError,
        ModelFileError,
        CorpusError,
        ChunkingError,
        IndexingError,
    ) as exc:
        raise _fail(str(exc)) from None

    action = "created" if result.created else "updated"
    typer.echo(
        f"{action} collection {settings.qdrant_collection!r}: {result.points} points "
        f"from {result.chunks} chunks ({result.stale_deleted} stale points deleted)\n"
        f"BM25 average length: measured {result.measured_avg_len:.2f}, "
        f"configured {settings.bm25_avg_len:g}\n"
        f"time: {time.perf_counter() - started:.1f} s in all, "
        f"{result.seconds:.1f} s encoding and upserting"
    )
