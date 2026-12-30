import pytest
from pydantic import ValidationError

from hybrid_rag.models import Chunk


def make_chunk(**overrides: object) -> Chunk:
    fields: dict[str, object] = {
        "article_id": "tcp",
        "chunk_index": 7,
        "title": "Transmission Control Protocol",
        "subject": "networking",
        "section_titles": ("Protocol operation > Connection establishment",),
        "text": "Hello.",
        "embedded_text": "Transmission Control Protocol > Protocol operation\n\nHello.",
        "source_url": "https://en.wikipedia.org/w/index.php?title=TCP&oldid=1",
        "token_count": 12,
    }
    fields.update(overrides)
    return Chunk(**fields)  # type: ignore[arg-type]


def test_chunk_id_is_stable_and_built_from_article_and_index() -> None:
    chunk = make_chunk()
    assert chunk.chunk_id == "tcp#0007"
    dumped = chunk.model_dump()
    assert dumped["chunk_id"] == "tcp#0007"  # stored with the payload
    assert Chunk(**dumped) == chunk


def test_chunk_is_immutable() -> None:
    chunk = make_chunk()
    with pytest.raises(ValidationError):
        chunk.text = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    "overrides",
    [
        {"chunk_index": -1},
        {"chunk_index": 10_000},
        {"article_id": "TCP"},
        {"section_titles": ()},
        {"text": ""},
        {"token_count": 0},
    ],
)
def test_chunk_fields_are_validated(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        make_chunk(**overrides)
