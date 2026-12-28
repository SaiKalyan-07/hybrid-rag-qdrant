import pytest
from pydantic import ValidationError

from hybrid_rag.models import Chunk


def test_chunk_id_is_stable_and_built_from_article_and_index() -> None:
    chunk = Chunk(article="tcp", section="Protocol operation", chunk_index=7, text="Hello.")
    assert chunk.chunk_id == "tcp#0007"
    assert Chunk(**chunk.model_dump()).chunk_id == chunk.chunk_id


def test_chunk_is_immutable_and_validated() -> None:
    chunk = Chunk(article="tcp", section="", chunk_index=0, text="Hello.")
    with pytest.raises(ValidationError):
        chunk.text = "changed"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        Chunk(article="tcp", section="", chunk_index=-1, text="Hello.")
