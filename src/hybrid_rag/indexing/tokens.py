"""Token counting with the embedding model's own tokenizer.

The chunker only needs something with a `count(text) -> int` method, so tests use a
fake counter and never download anything. The real counter loads the tokenizer file
pinned in the model spec, checks its git blob hash, and counts exactly what the model
will see: special tokens included, no truncation.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from hybrid_rag.embedding_models import DEFAULT_MODEL_CACHE_DIR, EmbeddingModelSpec

if TYPE_CHECKING:
    from tokenizers import Tokenizer

DEFAULT_CACHE_DIR = DEFAULT_MODEL_CACHE_DIR


class TokenCounter(Protocol):
    def count(self, text: str) -> int:
        """Number of tokens the model sees for `text`, special tokens included."""
        ...


class TokenizerError(Exception):
    """The tokenizer file could not be loaded, or is not the pinned one."""


def git_blob_sha1(data: bytes) -> str:
    """The hash git (and the Hugging Face Hub) gives a file: SHA-1 of a blob header plus data."""
    return hashlib.sha1(b"blob %d\x00" % len(data) + data, usedforsecurity=False).hexdigest()


def verify_tokenizer_file(path: Path, spec: EmbeddingModelSpec) -> None:
    """Raise TokenizerError unless `path` is byte for byte the pinned tokenizer file."""
    data = path.read_bytes()
    if len(data) != spec.tokenizer_size or git_blob_sha1(data) != spec.tokenizer_git_blob:
        raise TokenizerError(
            f"{path} is not {spec.hf_repo}/{spec.tokenizer_file} at revision {spec.revision} "
            f"(expected {spec.tokenizer_size} bytes, git blob {spec.tokenizer_git_blob}; "
            f"got {len(data)} bytes, git blob {git_blob_sha1(data)})"
        )


def download_tokenizer_file(spec: EmbeddingModelSpec, cache_dir: Path) -> Path:
    """Fetch only the tokenizer file at the pinned commit (or reuse the cached copy)."""
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=spec.hf_repo,
            filename=spec.tokenizer_file,
            revision=spec.revision,
            cache_dir=cache_dir,
        )
    )


class HFTokenCounter:
    """Counts tokens with a Hugging Face `tokenizers` tokenizer file."""

    def __init__(self, tokenizer_file: Path) -> None:
        from tokenizers import Tokenizer

        tokenizer: Tokenizer = Tokenizer.from_file(str(tokenizer_file))
        # A tokenizer file may enable truncation; then an over-long chunk would be
        # counted as exactly the limit and slip through the size check.
        tokenizer.no_truncation()
        tokenizer.no_padding()
        self._tokenizer = tokenizer

    def count(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=True).ids)


def load_token_counter(
    spec: EmbeddingModelSpec,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    download: Callable[[EmbeddingModelSpec, Path], Path] = download_tokenizer_file,
) -> HFTokenCounter:
    """The real counter for `spec`. Downloads the tokenizer file once, then verifies it."""
    path = download(spec, cache_dir)
    verify_tokenizer_file(path, spec)
    try:
        return HFTokenCounter(path)
    except Exception as exc:  # tokenizers raises plain Exception on a bad file
        raise TokenizerError(f"cannot load tokenizer {path}: {exc}") from exc
