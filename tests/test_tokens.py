"""The real tokenizer is never downloaded in tests: these cover the pinning and checks."""

import dataclasses
import subprocess
import sys
from pathlib import Path

import pytest

from hybrid_rag.embedding_models import SNOWFLAKE_ARCTIC_EMBED_M
from hybrid_rag.indexing.tokens import (
    TokenizerError,
    git_blob_sha1,
    load_token_counter,
    verify_tokenizer_file,
)


def test_git_blob_sha1_matches_git() -> None:
    # `printf 'hello\n' | git hash-object --stdin`
    assert git_blob_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_tokenizer_is_pinned_to_the_approved_revision_and_file() -> None:
    spec = SNOWFLAKE_ARCTIC_EMBED_M
    assert spec.hf_repo == "Snowflake/snowflake-arctic-embed-m"
    assert spec.revision == "fc74610d18462d218e312aa986ec5c8a75a98152"
    assert spec.tokenizer_file == "tokenizer.json"
    assert spec.tokenizer_size == 711_649
    assert spec.tokenizer_git_blob == "3c0e6344ec45a9a6e5a621d6711baf109c2d9f87"  # gitleaks:allow


def test_verify_accepts_the_pinned_bytes_and_rejects_others(tmp_path: Path) -> None:
    path = tmp_path / "tokenizer.json"
    path.write_bytes(b'{"fake": true}')
    pinned = dataclasses.replace(
        SNOWFLAKE_ARCTIC_EMBED_M,
        tokenizer_size=path.stat().st_size,
        tokenizer_git_blob=git_blob_sha1(path.read_bytes()),
    )
    verify_tokenizer_file(path, pinned)
    path.write_bytes(b'{"fake": false}')
    with pytest.raises(TokenizerError, match="is not Snowflake/snowflake-arctic-embed-m"):
        verify_tokenizer_file(path, pinned)


def test_load_rejects_a_file_that_is_not_the_pinned_one(tmp_path: Path) -> None:
    def fake_download(spec: object, cache_dir: Path) -> Path:
        path = cache_dir / "tokenizer.json"
        path.write_text("{}", encoding="utf-8")
        return path

    with pytest.raises(TokenizerError, match="expected 711649 bytes"):
        load_token_counter(SNOWFLAKE_ARCTIC_EMBED_M, tmp_path, download=fake_download)


def test_chunker_does_not_import_the_tokenizer_libraries() -> None:
    code = (
        "import sys, hybrid_rag.indexing.chunker, hybrid_rag.indexing.tokens, hybrid_rag.config; "
        "print(sorted(m for m in ('tokenizers', 'huggingface_hub') if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
