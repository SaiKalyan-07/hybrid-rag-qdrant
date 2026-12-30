import socket

import pytest
from qdrant_client import QdrantClient
from typer.testing import CliRunner

from hybrid_rag import store
from hybrid_rag.cli import app

runner = CliRunner()


def test_help_lists_the_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "index" in result.output
    assert "download-models" in result.output


def test_index_help_shows_rebuild() -> None:
    result = runner.invoke(app, ["index", "--help"])
    assert result.exit_code == 0
    assert "--rebuild" in result.output


def test_index_fails_clearly_when_qdrant_is_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setenv("HYBRID_RAG_QDRANT_URL", f"http://127.0.0.1:{port}")
    result = runner.invoke(app, ["index"])
    assert result.exit_code == 1
    assert "Qdrant is not reachable" in result.output
    assert "docker compose up -d" in result.output


def test_index_fails_clearly_when_model_files_are_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(store, "connect", lambda url, api_key=None: QdrantClient(":memory:"))
    result = runner.invoke(app, ["index"])
    assert result.exit_code == 1
    assert "missing model file" in result.output
    assert "hybrid-rag download-models" in result.output


def test_invalid_settings_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HYBRID_RAG_INDEX_BATCH_SIZE", "0")
    result = runner.invoke(app, ["index"])
    assert result.exit_code == 1
    assert "HYBRID_RAG_INDEX_BATCH_SIZE" in result.output
