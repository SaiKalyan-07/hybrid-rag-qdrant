import hashlib
from dataclasses import dataclass
from pathlib import Path

import pytest

from hybrid_rag.embedding_models import BM25, SNOWFLAKE_ARCTIC_EMBED_M, ModelFile
from hybrid_rag.indexing.tokens import git_blob_sha1
from hybrid_rag.model_files import (
    ModelFileError,
    download_model_files,
    file_digests,
    snapshot_dir,
    verified_model_dir,
    verify_file,
)

ONNX = b"fake onnx weights " * 1000
CONFIG = b'{"pad_token_id": 0}'


@dataclass(frozen=True)
class FakeModel:
    hf_repo: str = "Org/fake-model"
    revision: str = "0" * 40
    files: tuple[ModelFile, ...] = (
        ModelFile("onnx/model.onnx", len(ONNX), sha256=hashlib.sha256(ONNX).hexdigest()),
        ModelFile("config.json", len(CONFIG), git_blob=git_blob_sha1(CONFIG)),
    )


CONTENT = {"onnx/model.onnx": ONNX, "config.json": CONFIG}


def write_files(folder: Path, content: dict[str, bytes]) -> None:
    for name, data in content.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)


def test_snapshot_dir_follows_the_hugging_face_cache_layout(tmp_path: Path) -> None:
    folder = snapshot_dir(SNOWFLAKE_ARCTIC_EMBED_M, tmp_path)
    assert folder == (
        tmp_path
        / "models--Snowflake--snowflake-arctic-embed-m"
        / "snapshots"
        / SNOWFLAKE_ARCTIC_EMBED_M.revision
    )


def test_file_digests_match_hashlib_and_git(tmp_path: Path) -> None:
    path = tmp_path / "f.bin"
    data = bytes(range(256)) * 5000  # spans several read pieces
    path.write_bytes(data)
    assert file_digests(path) == (len(data), hashlib.sha256(data).hexdigest(), git_blob_sha1(data))


def test_git_blob_of_known_content() -> None:
    # `printf 'hello\n' | git hash-object --stdin`
    assert git_blob_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (ONNX[:-1], "bytes"),
        (ONNX[:-1] + b"X", "SHA-256"),
    ],
)
def test_verify_file_rejects_wrong_size_or_hash(tmp_path: Path, data: bytes, message: str) -> None:
    path = tmp_path / "model.onnx"
    path.write_bytes(data)
    with pytest.raises(ModelFileError, match=message):
        verify_file(path, FakeModel().files[0])


def test_verify_file_checks_git_blob(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_bytes(CONFIG.upper())
    with pytest.raises(ModelFileError, match="git blob"):
        verify_file(path, FakeModel().files[1])


def test_verified_model_dir_returns_the_folder_when_every_file_matches(tmp_path: Path) -> None:
    model = FakeModel()
    write_files(snapshot_dir(model, tmp_path), CONTENT)
    assert verified_model_dir(model, tmp_path) == snapshot_dir(model, tmp_path)


def test_missing_file_points_to_the_download_command(tmp_path: Path) -> None:
    model = FakeModel()
    write_files(snapshot_dir(model, tmp_path), {"config.json": CONFIG})
    with pytest.raises(ModelFileError) as info:
        verified_model_dir(model, tmp_path)
    assert "missing model file" in str(info.value)
    assert "hybrid-rag download-models" in str(info.value)


def test_download_fetches_each_pinned_file_at_the_pinned_revision(tmp_path: Path) -> None:
    model = FakeModel()
    calls = []

    def fake_download(repo: str, filename: str, revision: str, cache_dir: Path) -> Path:
        calls.append((repo, filename, revision))
        path = snapshot_dir(model, cache_dir) / filename
        write_files(snapshot_dir(model, cache_dir), {filename: CONTENT[filename]})
        return path

    folder = download_model_files(model, tmp_path, download=fake_download)
    assert folder == snapshot_dir(model, tmp_path)
    assert calls == [(model.hf_repo, f.path, model.revision) for f in model.files]


def test_download_rejects_a_changed_file(tmp_path: Path) -> None:
    model = FakeModel()

    def tampered(repo: str, filename: str, revision: str, cache_dir: Path) -> Path:
        write_files(snapshot_dir(model, cache_dir), {filename: b"changed"})
        return snapshot_dir(model, cache_dir) / filename

    with pytest.raises(ModelFileError):
        download_model_files(model, tmp_path, download=tampered)


def test_model_file_needs_exactly_one_hash() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        ModelFile("x", 1)
    with pytest.raises(ValueError, match="exactly one"):
        ModelFile("x", 1, sha256="a", git_blob="b")


def test_pinned_files_are_the_approved_ones() -> None:
    files = {f.path: f for f in SNOWFLAKE_ARCTIC_EMBED_M.files}
    assert set(files) == {
        "onnx/model.onnx",
        "tokenizer.json",
        "tokenizer_config.json",
        "config.json",
        "special_tokens_map.json",
    }
    onnx = files["onnx/model.onnx"]
    assert onnx.size == 435_811_541
    assert onnx.sha256 == "564e6c65ee0c739a486702e9e3e9b33c3f697c19c34dbe886bce9eec497ce971"
    assert files["tokenizer.json"].git_blob == SNOWFLAKE_ARCTIC_EMBED_M.tokenizer_git_blob
    assert [f.path for f in BM25.files] == ["english.txt"]
    assert BM25.revision == "22b8d2af71a76161e18dd432d2cee0eefa66e412"
