"""Dense and sparse (BM25) encoders.

The pipeline depends only on the two protocols, so tests use fake encoders. The real
ones run FastEmbed fully offline: each loads its files from the verified local folder
(`specific_model_path`, `local_files_only=True`) and runs on the CPU only, so no code
path can download a model or pick an execution provider that fetches one.

Documents are encoded as they are. The dense model's query prefix belongs to queries
only and is not used here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from hybrid_rag.embedding_models import EmbeddingModelSpec, SparseModelSpec

if TYPE_CHECKING:
    from fastembed import TextEmbedding
    from fastembed.sparse.bm25 import Bm25

CPU_ONLY = ["CPUExecutionProvider"]


class EncoderError(Exception):
    """A model returned something other than what its spec promises."""


@dataclass(frozen=True)
class SparseVector:
    indices: list[int]
    values: list[float]


class DenseEncoder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in order."""
        ...


class SparseEncoder(Protocol):
    avg_len: float
    """The BM25 average document length the term weights are computed with."""

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        """One sparse vector per text, in order."""
        ...

    def document_length(self, text: str) -> int:
        """The length BM25 uses for `text` (|d| in the formula)."""
        ...


class FastEmbedDenseEncoder:
    """The pinned dense model through FastEmbed: CLS pooling, L2-normalized vectors."""

    def __init__(
        self, spec: EmbeddingModelSpec, model_dir: Path, threads: int | None = None
    ) -> None:
        from fastembed import TextEmbedding

        self._spec = spec
        self._model: TextEmbedding = TextEmbedding(
            model_name=spec.name,
            specific_model_path=str(model_dir),
            local_files_only=True,
            providers=CPU_ONLY,
            threads=threads,
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = [
            vector.tolist() for vector in self._model.embed(list(texts), batch_size=len(texts))
        ]
        for vector in vectors:
            if len(vector) != self._spec.vector_size:
                raise EncoderError(
                    f"{self._spec.name} returned a {len(vector)}-dimension vector, "
                    f"expected {self._spec.vector_size}"
                )
        return vectors


class FastEmbedBm25Encoder:
    """FastEmbed's BM25 with the stopword file from the verified local folder."""

    def __init__(self, spec: SparseModelSpec, model_dir: Path, avg_len: float) -> None:
        from fastembed.sparse.bm25 import Bm25

        self.avg_len = avg_len
        self._model: Bm25 = Bm25(
            model_name=spec.name,
            specific_model_path=str(model_dir),
            local_files_only=True,
            k=spec.k,
            b=spec.b,
            avg_len=avg_len,
            language=spec.language,
        )

    def embed_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        return [
            SparseVector(
                indices=[int(i) for i in embedding.indices],
                values=[float(v) for v in embedding.values],
            )
            for embedding in self._model.embed(list(texts))
        ]

    def document_length(self, text: str) -> int:
        """|d| exactly as FastEmbed 0.10 computes it for the term weights.

        That is the number of tokens left after punctuation, stopwords and overlong
        tokens are dropped and the rest are stemmed. It is not `Bm25.token_count`,
        which counts tokens before that filtering. FastEmbed has no public method for
        this, so these are its own document steps; a test checks the result against
        the weights FastEmbed returns, and the dependency is pinned below 0.11.
        """
        from fastembed.common.utils import remove_non_alphanumeric

        model = self._model
        return len(model._stem(model.tokenizer.tokenize(remove_non_alphanumeric(text))))
