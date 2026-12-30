"""Core data models shared by the pipeline stages."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, computed_field

ARTICLE_ID_PATTERN = r"^[a-z0-9]+(?:-[a-z0-9]+)*$"


class Chunk(BaseModel):
    """A piece of one article, the unit that is indexed, retrieved and cited."""

    model_config = ConfigDict(frozen=True)

    article_id: str = Field(pattern=ARTICLE_ID_PATTERN, description="Article id, e.g. 'tcp'.")
    chunk_index: int = Field(ge=0, le=9999, description="Position of the chunk in its article.")
    title: str = Field(min_length=1, description="Article title.")
    subject: str = Field(min_length=1, description="e.g. 'networking'.")
    section_titles: tuple[str, ...] = Field(
        min_length=1,
        description="Heading path of each section the chunk covers, e.g. "
        "'Protocol operation > Connection establishment'; 'Introduction' for the lead.",
    )
    text: str = Field(min_length=1, description="The chunk's own text, shown and cited.")
    embedded_text: str = Field(
        min_length=1, description="Article and section titles, then the text: what is encoded."
    )
    source_url: str = Field(min_length=1, description="Permanent link to the pinned revision.")
    token_count: int = Field(gt=0, description="Tokens in embedded_text, special tokens included.")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def chunk_id(self) -> str:
        """Stable ID built from the article and the chunk number, e.g. 'tcp#0007'."""
        return f"{self.article_id}#{self.chunk_index:04d}"
