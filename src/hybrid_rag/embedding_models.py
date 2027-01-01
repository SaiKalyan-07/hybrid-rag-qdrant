"""The supported embedding models, each pinned to one exact revision.

One setting (`HYBRID_RAG_EMBEDDING_MODEL`) picks the dense model. Everything tied to
that choice lives here, so it cannot drift apart: the Hugging Face repository and
commit, every file FastEmbed reads with its size and hash, the vector size, the token
limit, the query prefix and the tokenizer file used to count tokens when chunking.

The sparse model is FastEmbed's BM25 (`Qdrant/bm25`). It has no weights: from its
repository it needs only the stopword list.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL_CACHE_DIR = Path(".cache") / "huggingface"


@dataclass(frozen=True)
class ModelFile:
    """One file of a model repository at the pinned commit."""

    path: str
    """Path inside the repository, with forward slashes, e.g. 'onnx/model.onnx'."""
    size: int
    sha256: str | None = None
    """For files stored with Git LFS: the SHA-256 of the content (the Hub shows it)."""
    git_blob: str | None = None
    """For files stored in git itself: the git blob SHA-1 (the Hub's file id)."""

    def __post_init__(self) -> None:
        if (self.sha256 is None) == (self.git_blob is None):
            raise ValueError(f"{self.path}: give exactly one of sha256 or git_blob")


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
    model_files: tuple[ModelFile, ...]
    """Every other file FastEmbed reads from the model folder (the ONNX model first)."""

    @property
    def files(self) -> tuple[ModelFile, ...]:
        """All files to download and verify: the model files plus the tokenizer."""
        tokenizer = ModelFile(
            self.tokenizer_file, self.tokenizer_size, git_blob=self.tokenizer_git_blob
        )
        return (*self.model_files, tokenizer)


@dataclass(frozen=True)
class SparseModelSpec:
    """FastEmbed's BM25: tokenize, drop stopwords, stem, then BM25 term weights.

    IDF is not part of the vectors: Qdrant computes it (the collection's IDF modifier).
    """

    name: str
    """The model name FastEmbed uses."""
    hf_repo: str
    revision: str
    language: str
    """Picks the Snowball stemmer and the stopword file `<language>.txt`."""
    k: float
    b: float
    files: tuple[ModelFile, ...]


# Hashes below are public file ids from the Hugging Face Hub API, not secrets.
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
    model_files=(
        ModelFile(
            "onnx/model.onnx",
            435_811_541,
            sha256="564e6c65ee0c739a486702e9e3e9b33c3f697c19c34dbe886bce9eec497ce971",
        ),
        ModelFile(
            "tokenizer_config.json", 1_381, git_blob="3772ddb2c7fa37c7836b04d062dc319f095deabe"
        ),
        ModelFile("config.json", 738, git_blob="7926f2c874ad326f5f309f7ff83bd46de34b1bc3"),
        ModelFile(
            "special_tokens_map.json", 695, git_blob="9bbecc17cabbcbd3112c14d6982b51403b264bfa"
        ),
    ),
)

EMBEDDING_MODELS: dict[str, EmbeddingModelSpec] = {
    spec.name: spec for spec in (SNOWFLAKE_ARCTIC_EMBED_M,)
}
DEFAULT_EMBEDDING_MODEL = SNOWFLAKE_ARCTIC_EMBED_M.name

BM25 = SparseModelSpec(
    name="Qdrant/bm25",
    hf_repo="Qdrant/bm25",
    revision="22b8d2af71a76161e18dd432d2cee0eefa66e412",
    language="english",
    k=1.2,
    b=0.75,
    files=(ModelFile("english.txt", 936, git_blob="1280aa3b08d64b846272b2d23314377200db36e9"),),
)


def get_embedding_model(name: str) -> EmbeddingModelSpec:
    """Return the pinned spec for `name`, or raise KeyError naming the supported models."""
    try:
        return EMBEDDING_MODELS[name]
    except KeyError:
        known = ", ".join(sorted(EMBEDDING_MODELS))
        raise KeyError(f"unknown embedding model {name!r}; supported: {known}") from None
