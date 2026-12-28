"""Core data models shared by the pipeline stages."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Chunk(BaseModel):
    """A piece of one article, the unit that is indexed, retrieved and cited."""

    model_config = ConfigDict(frozen=True)

    article: str = Field(min_length=1, description="Article slug, e.g. 'tcp'.")
    section: str = Field(description="Heading path, e.g. 'Protocol operation > Handshake'.")
    chunk_index: int = Field(ge=0, description="Position of the chunk within its article.")
    text: str = Field(min_length=1)

    @property
    def chunk_id(self) -> str:
        """Stable ID built from the article and the chunk number."""
        return f"{self.article}#{self.chunk_index:04d}"
