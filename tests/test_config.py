from pathlib import Path

import pytest

from hybrid_rag.config import BM25_AVG_LEN_MEASURED, ConfigError, Settings, load_settings

FAKE_GEMINI_KEY = "fake-gemini-key-for-tests-0123456789"
FAKE_QDRANT_KEY = "fake-qdrant-key-for-tests-9876543210"
ENV_EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"


def test_defaults_match_the_agreed_values() -> None:
    s = load_settings(env_file=None)
    assert s.qdrant_url == "http://127.0.0.1:6333"
    assert s.qdrant_api_key is None
    assert s.qdrant_collection == "wikipedia_cs"
    assert s.embedding_model == "snowflake/snowflake-arctic-embed-m"
    assert s.chunk_size_tokens == 350
    assert s.chunk_overlap_tokens == 50
    assert s.chunk_max_tokens == 512
    assert s.chunk_merge_min_tokens == 100
    assert (s.dense_candidates, s.sparse_candidates) == (20, 20)
    assert s.rrf_k == 60
    assert s.top_k == 5
    assert s.bm25_avg_len == BM25_AVG_LEN_MEASURED
    assert s.model_cache_dir == Path(".cache") / "huggingface"
    assert s.index_batch_size == 64
    assert s.gemini_api_key is None


def test_blank_indexing_values_mean_the_default(tmp_path: Path) -> None:
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "HYBRID_RAG_BM25_AVG_LEN=\nHYBRID_RAG_MODEL_CACHE_DIR=\nHYBRID_RAG_INDEX_BATCH_SIZE= \n",
        encoding="utf-8",
    )
    s = load_settings(env_file=env_file)
    assert s.bm25_avg_len == BM25_AVG_LEN_MEASURED
    assert s.model_cache_dir == Path(".cache") / "huggingface"
    assert s.index_batch_size == 64


def test_embedding_model_fixes_revision_vector_size_tokenizer_and_query_prefix() -> None:
    spec = load_settings(env_file=None).embedding_spec
    assert spec.hf_repo == "Snowflake/snowflake-arctic-embed-m"
    assert spec.revision == "fc74610d18462d218e312aa986ec5c8a75a98152"
    assert spec.vector_size == 768
    assert spec.max_tokens == 512
    assert spec.tokenizer_file == "tokenizer.json"
    assert spec.query_prefix == "Represent this sentence for searching relevant passages: "


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HYBRID_RAG_TOP_K", "8")
    monkeypatch.setenv("HYBRID_RAG_QDRANT_URL", "https://qdrant.example.com/")
    monkeypatch.setenv("HYBRID_RAG_LOG_LEVEL", "debug")
    s = load_settings(env_file=None)
    assert s.top_k == 8
    assert s.qdrant_url == "https://qdrant.example.com"
    assert s.log_level == "DEBUG"


def test_env_file_is_read(tmp_path: Path) -> None:
    env_file = tmp_path / "test.env"
    env_file.write_text("HYBRID_RAG_RRF_K=10\nHYBRID_RAG_BM25_AVG_LEN=312.5\n", encoding="utf-8")
    s = load_settings(env_file=env_file)
    assert s.rrf_k == 10
    assert s.bm25_avg_len == 312.5


def test_env_example_lists_every_setting_and_loads() -> None:
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    for field in Settings.model_fields:
        assert f"HYBRID_RAG_{field.upper()}=" in text, field
    # The example loads cleanly and holds no secrets.
    s = load_settings(env_file=ENV_EXAMPLE)
    assert s.secret_values() == []


def test_missing_gemini_key_gives_a_clear_error_only_when_needed() -> None:
    s = load_settings(env_file=None)  # loading works without the key
    with pytest.raises(ConfigError) as info:
        s.require_gemini_api_key()
    message = str(info.value)
    assert "HYBRID_RAG_GEMINI_API_KEY is not set" in message
    assert ".env.example" in message


def test_blank_gemini_key_counts_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HYBRID_RAG_GEMINI_API_KEY", "   ")
    with pytest.raises(ConfigError, match="HYBRID_RAG_GEMINI_API_KEY is not set"):
        load_settings(env_file=None).require_gemini_api_key()


def test_gemini_key_is_returned_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HYBRID_RAG_GEMINI_API_KEY", FAKE_GEMINI_KEY)
    assert load_settings(env_file=None).require_gemini_api_key() == FAKE_GEMINI_KEY


@pytest.mark.parametrize(
    ("name", "value", "expected"),
    [
        ("HYBRID_RAG_QDRANT_URL", "", "HYBRID_RAG_QDRANT_URL: must start with http://"),
        ("HYBRID_RAG_QDRANT_COLLECTION", "", "HYBRID_RAG_QDRANT_COLLECTION:"),
        ("HYBRID_RAG_TOP_K", "five", "HYBRID_RAG_TOP_K:"),
        ("HYBRID_RAG_TOP_K", "0", "HYBRID_RAG_TOP_K: Input should be greater than 0"),
        ("HYBRID_RAG_LOG_LEVEL", "loud", "HYBRID_RAG_LOG_LEVEL:"),
        ("HYBRID_RAG_CHUNK_OVERLAP_TOKENS", "400", "must be smaller than"),
        ("HYBRID_RAG_CHUNK_SIZE_TOKENS", "600", "must not be larger than HYBRID_RAG_CHUNK_MAX"),
        ("HYBRID_RAG_CHUNK_MAX_TOKENS", "1024", "larger than the embedding model's limit (512)"),
        ("HYBRID_RAG_CHUNK_MERGE_MIN_TOKENS", "-1", "HYBRID_RAG_CHUNK_MERGE_MIN_TOKENS:"),
        ("HYBRID_RAG_EMBEDDING_MODEL", "BAAI/bge-base", "HYBRID_RAG_EMBEDDING_MODEL: must be one"),
    ],
)
def test_invalid_or_empty_values_give_a_clear_error(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str, expected: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError) as info:
        load_settings(env_file=None)
    assert expected in str(info.value)
    assert "Invalid settings:" in str(info.value)


def test_misspelled_setting_in_env_file_is_reported(tmp_path: Path) -> None:
    env_file = tmp_path / "test.env"
    env_file.write_text("HYBRID_RAG_TOPK=3\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="HYBRID_RAG_TOPK: unknown setting"):
        load_settings(env_file=env_file)


def test_misspelled_environment_variable_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HYBRID_RAG_GEMINI_KEY", FAKE_GEMINI_KEY)
    with pytest.raises(ConfigError) as info:
        load_settings(env_file=None)
    assert "HYBRID_RAG_GEMINI_KEY: unknown setting" in str(info.value)
    assert FAKE_GEMINI_KEY not in str(info.value)


def test_other_tools_keys_in_env_file_are_ignored(tmp_path: Path) -> None:
    env_file = tmp_path / "test.env"
    env_file.write_text("SOME_OTHER_TOOL=1\nexport HYBRID_RAG_TOP_K=7\n", encoding="utf-8")
    assert load_settings(env_file=env_file).top_k == 7


def test_error_message_never_contains_the_input_value(monkeypatch: pytest.MonkeyPatch) -> None:
    bad_url = f"ftp://{FAKE_QDRANT_KEY}@example.com"
    monkeypatch.setenv("HYBRID_RAG_QDRANT_URL", bad_url)
    with pytest.raises(ConfigError) as info:
        load_settings(env_file=None)
    assert FAKE_QDRANT_KEY not in str(info.value)
    assert info.value.__cause__ is None


def test_secrets_do_not_appear_in_repr_or_str(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HYBRID_RAG_GEMINI_API_KEY", FAKE_GEMINI_KEY)
    monkeypatch.setenv("HYBRID_RAG_QDRANT_API_KEY", FAKE_QDRANT_KEY)
    s = load_settings(env_file=None)
    for text in (repr(s), str(s), s.model_dump_json()):
        assert FAKE_GEMINI_KEY not in text
        assert FAKE_QDRANT_KEY not in text
