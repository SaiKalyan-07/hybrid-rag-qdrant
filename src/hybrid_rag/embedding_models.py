"""The supported dense embedding models, each pinned to one exact revision.

One setting (`HYBRID_RAG_EMBEDDING_MODEL`) picks the model. Everything tied to that
choice lives here, so it cannot drift apart: the Hugging Face repository and commit,
the vector size, the token limit, the query prefix and the tokenizer file used to
count tokens when chunking.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddingModelSpec:
    name: str
    """The setting value; also the model name FastEmbed uses."""
    hf_repo: str
    revision: str
    """Full commit SHA of `hf_repo`. Every file of the model comes from this commit."""
    vector_size: int
    max_tokens: int
    """Longest input the model accepts, special tokens included."""
    query_prefix: str
    """Put in front of queries only, never in front of documents. FastEmbed does not add it."""
    tokenizer_file: str
    tokenizer_size: int
    tokenizer_git_blob: str
    """Git blob SHA-1 of the tokenizer file at `revision`, checked after download."""


SNOWFLAKE_ARCTIC_EMBED_M = EmbeddingModelSpec(
    name="snowflake/snowflake-arctic-embed-m",
    hf_repo="Snowflake/snowflake-arctic-embed-m",
    revision="fc74610d18462d218e312aa986ec5c8a75a98152",
    vector_size=768,
    max_tokens=512,
    query_prefix="Represent this sentence for searching relevant passages: ",
    tokenizer_file="tokenizer.json",
    tokenizer_size=711_649,
    tokenizer_git_blob="3c0e6344ec45a9a6e5a621d6711baf109c2d9f87",  # gitleaks:allow
)

EMBEDDING_MODELS: dict[str, EmbeddingModelSpec] = {
    spec.name: spec for spec in (SNOWFLAKE_ARCTIC_EMBED_M,)
}
DEFAULT_EMBEDDING_MODEL = SNOWFLAKE_ARCTIC_EMBED_M.name


def get_embedding_model(name: str) -> EmbeddingModelSpec:
    """Return the pinned spec for `name`, or raise KeyError naming the supported models."""
    try:
        return EMBEDDING_MODELS[name]
    except KeyError:
        known = ", ".join(sorted(EMBEDDING_MODELS))
        raise KeyError(f"unknown embedding model {name!r}; supported: {known}") from None
