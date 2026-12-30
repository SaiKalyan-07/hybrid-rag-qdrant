"""Model files: download them once at the pinned commit, then verify before every use.

`download_model_files` is the only code that contacts the Hugging Face Hub (through
the `hybrid-rag download-models` command). Everything else reads the local copy with
`verified_model_dir`, which checks each file's size and hash and returns the folder
FastEmbed loads through `specific_model_path`.

The files live in the standard Hugging Face cache layout:
`<cache_dir>/models--<org>--<name>/snapshots/<commit>/<path>`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from hybrid_rag.embedding_models import ModelFile

_READ_SIZE = 1 << 20


class PinnedModel(Protocol):
    @property
    def hf_repo(self) -> str: ...
    @property
    def revision(self) -> str: ...
    @property
    def files(self) -> tuple[ModelFile, ...]: ...


class ModelFileError(Exception):
    """A model file is missing, or is not byte for byte the pinned one."""


Downloader = Callable[[str, str, str, Path], Path]
"""(repo, path in repo, revision, cache_dir) -> local path of the downloaded file."""


def snapshot_dir(model: PinnedModel, cache_dir: Path) -> Path:
    """The folder holding the model's files at its pinned commit."""
    return cache_dir / f"models--{model.hf_repo.replace('/', '--')}" / "snapshots" / model.revision


def file_digests(path: Path) -> tuple[int, str, str]:
    """Size, SHA-256 and git blob SHA-1 of a file, read in pieces (models are large)."""
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(b"blob %d\x00" % size, usedforsecurity=False)
    with path.open("rb") as handle:
        while piece := handle.read(_READ_SIZE):
            sha256.update(piece)
            blob.update(piece)
    return size, sha256.hexdigest(), blob.hexdigest()


def verify_file(path: Path, expected: ModelFile) -> None:
    """Raise ModelFileError unless `path` has the pinned size and hash."""
    if not path.is_file():
        raise ModelFileError(f"missing model file {path}")
    size = path.stat().st_size
    if size != expected.size:
        raise ModelFileError(
            f"{path} has {size} bytes; the pinned {expected.path} has {expected.size}"
        )
    _, sha256, blob = file_digests(path)
    if expected.sha256 is not None and sha256 != expected.sha256:
        raise ModelFileError(f"{path}: SHA-256 {sha256}, expected {expected.sha256}")
    if expected.git_blob is not None and blob != expected.git_blob:
        raise ModelFileError(f"{path}: git blob {blob}, expected {expected.git_blob}")


def verified_model_dir(model: PinnedModel, cache_dir: Path) -> Path:
    """Check every pinned file of `model` and return its folder. Never downloads."""
    folder = snapshot_dir(model, cache_dir)
    try:
        for expected in model.files:
            verify_file(folder / expected.path, expected)
    except ModelFileError as exc:
        raise ModelFileError(
            f"{exc}\nModel {model.hf_repo} at {model.revision} is missing or changed. "
            "Run `hybrid-rag download-models` to fetch the pinned files."
        ) from None
    return folder


def hf_download(repo: str, filename: str, revision: str, cache_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(repo_id=repo, filename=filename, revision=revision, cache_dir=cache_dir)
    )


def download_model_files(
    model: PinnedModel, cache_dir: Path, download: Downloader = hf_download
) -> Path:
    """Fetch exactly the pinned files of `model` (reusing cached ones), then verify them."""
    folder = snapshot_dir(model, cache_dir)
    for expected in model.files:
        local = download(model.hf_repo, expected.path, model.revision, cache_dir)
        if local.resolve() != (folder / expected.path).resolve():
            raise ModelFileError(f"downloaded {expected.path} to {local}, expected under {folder}")
        verify_file(local, expected)
    return folder
