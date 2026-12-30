"""Typed settings, read from environment variables and an optional `.env` file.

Every setting has a safe default except the API keys. The Qdrant key is optional
(a local Docker Qdrant needs none). The Gemini key is optional at load time and is
checked only when an answer is generated, via `Settings.require_gemini_api_key`.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_core import PydanticUseDefault
from pydantic_settings import BaseSettings, SettingsConfigDict

from hybrid_rag.embedding_models import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MODEL_CACHE_DIR,
    EMBEDDING_MODELS,
    EmbeddingModelSpec,
    get_embedding_model,
)

ENV_PREFIX = "HYBRID_RAG_"
DEFAULT_ENV_FILE = Path(".env")

BM25_AVG_LEN_MEASURED = 111.18
"""Mean BM25 length of the 1,037 default chunks' embedded_text; see docs/decisions.md."""

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class ConfigError(Exception):
    """A setting is missing or invalid. The message names the environment variable."""


def env_name(field: str) -> str:
    """Return the environment variable name for a settings field."""
    return f"{ENV_PREFIX}{field.upper()}"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_file=DEFAULT_ENV_FILE,
        env_file_encoding="utf-8",
        # Other tools' keys in .env are fine; misspelled HYBRID_RAG_* names are
        # caught by load_settings instead.
        extra="ignore",
        frozen=True,
    )

    # Qdrant
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = Field(default="wikipedia_cs", min_length=1)

    # Models. The embedding model fixes its revision, vector size, tokenizer and
    # query prefix (see embedding_models.py); it is used for indexing and queries.
    embedding_model: str = Field(default=DEFAULT_EMBEDDING_MODEL, min_length=1)
    gemini_model: str = Field(default="gemini-3.5-flash-lite", min_length=1)
    gemini_api_key: SecretStr | None = None

    # Chunking (token counts)
    chunk_size_tokens: int = Field(default=350, gt=0)
    chunk_overlap_tokens: int = Field(default=50, ge=0)
    # Hard limit per chunk, special tokens included. At most the model's limit.
    chunk_max_tokens: int = Field(default=512, gt=0)
    # Sibling sections under one ## heading that are shorter than this are merged
    # (only while the merged chunk fits the chunk size). 0 turns merging off.
    chunk_merge_min_tokens: int = Field(default=100, ge=0)

    # Retrieval
    dense_candidates: int = Field(default=20, gt=0)
    sparse_candidates: int = Field(default=20, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    top_k: int = Field(default=5, gt=0)

    # Indexing
    # BM25 average document length: the mean BM25 length of the chunks' embedded_text,
    # measured with BM25's own tokenization. `index` re-measures it and stops if this
    # value is more than 1% off, so change it only when the corpus or chunking changes.
    bm25_avg_len: float = Field(default=BM25_AVG_LEN_MEASURED, gt=0)
    # Pinned model files are downloaded here by `hybrid-rag download-models`.
    model_cache_dir: Path = DEFAULT_MODEL_CACHE_DIR
    # Chunks encoded and upserted per batch.
    index_batch_size: int = Field(default=64, gt=0)

    # Logging
    log_level: LogLevel = "INFO"

    @field_validator("qdrant_api_key", "gemini_api_key", mode="before")
    @classmethod
    def _blank_means_unset(cls, value: object) -> object:
        # A line like `HYBRID_RAG_GEMINI_API_KEY=` in .env means "not set".
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("bm25_avg_len", "model_cache_dir", "index_batch_size", mode="before")
    @classmethod
    def _blank_means_default(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            raise PydanticUseDefault
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value

    @field_validator("qdrant_url")
    @classmethod
    def _check_url(cls, value: str) -> str:
        value = value.strip()
        if not value.startswith(("http://", "https://")):
            raise ValueError("must start with http:// or https://")
        return value.rstrip("/")

    @field_validator("embedding_model")
    @classmethod
    def _check_embedding_model(cls, value: str) -> str:
        if value not in EMBEDDING_MODELS:
            raise ValueError(f"must be one of: {', '.join(sorted(EMBEDDING_MODELS))}")
        return value

    @model_validator(mode="after")
    def _check_chunk_sizes(self) -> Settings:
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError(
                f"{env_name('chunk_overlap_tokens')} ({self.chunk_overlap_tokens}) must be "
                f"smaller than {env_name('chunk_size_tokens')} ({self.chunk_size_tokens})"
            )
        if self.chunk_size_tokens > self.chunk_max_tokens:
            raise ValueError(
                f"{env_name('chunk_size_tokens')} ({self.chunk_size_tokens}) must not be "
                f"larger than {env_name('chunk_max_tokens')} ({self.chunk_max_tokens})"
            )
        model_limit = get_embedding_model(self.embedding_model).max_tokens
        if self.chunk_max_tokens > model_limit:
            raise ValueError(
                f"{env_name('chunk_max_tokens')} ({self.chunk_max_tokens}) must not be "
                f"larger than the embedding model's limit ({model_limit})"
            )
        return self

    @property
    def embedding_spec(self) -> EmbeddingModelSpec:
        """The pinned revision, vector size, tokenizer and query prefix of the model."""
        return get_embedding_model(self.embedding_model)

    def require_gemini_api_key(self) -> str:
        """Return the Gemini API key, or raise a clear error if it is not set."""
        if self.gemini_api_key is None:
            raise ConfigError(
                f"{env_name('gemini_api_key')} is not set. It is needed only for "
                "answering questions. Add it to your .env file (see .env.example) "
                "or set it as an environment variable."
            )
        return self.gemini_api_key.get_secret_value()

    def secret_values(self) -> list[str]:
        """Return the secret values that are set, for redaction in logs."""
        secrets = (self.qdrant_api_key, self.gemini_api_key)
        return [s.get_secret_value() for s in secrets if s is not None]


def load_settings(env_file: str | Path | None = DEFAULT_ENV_FILE) -> Settings:
    """Load settings from the environment and `env_file` (None: environment only).

    Raises ConfigError with one line per problem. Input values are never included
    in the message, so a mistyped secret cannot leak into a terminal or a log.
    """
    problems = [
        f"  - {name}: unknown setting (check the spelling)"
        for name in sorted(_unknown_prefixed_names(env_file))
    ]
    try:
        settings = Settings(_env_file=env_file)  # type: ignore[call-arg]
    except ValidationError as exc:
        problems += _format_errors(exc)
        settings = None
    if problems:
        raise ConfigError("\n".join(["Invalid settings:", *problems])) from None
    assert settings is not None
    return settings


_ENV_FILE_KEY = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")


def _unknown_prefixed_names(env_file: str | Path | None) -> set[str]:
    """HYBRID_RAG_* names in the environment or env file that match no setting.

    Only key names are read here, never values.
    """
    names = set(os.environ)
    if env_file is not None and Path(env_file).is_file():
        for line in Path(env_file).read_text(encoding="utf-8").splitlines():
            if match := _ENV_FILE_KEY.match(line):
                names.add(match.group(1))
    known = {env_name(field) for field in Settings.model_fields}
    # Case-insensitive, as environment variables are on Windows.
    return {
        name for name in names if name.upper().startswith(ENV_PREFIX) and name.upper() not in known
    }


def _format_errors(exc: ValidationError) -> list[str]:
    lines = []
    for error in exc.errors(include_input=False, include_url=False):
        loc = error["loc"]
        message = error["msg"].removeprefix("Value error, ")
        if loc:
            lines.append(f"  - {env_name(str(loc[0]))}: {message}")
        else:
            lines.append(f"  - {message}")
    return lines
