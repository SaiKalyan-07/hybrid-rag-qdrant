import io
import logging

import pytest

from hybrid_rag.config import load_settings
from hybrid_rag.logging_setup import REDACTED, configure_logging

FAKE_GEMINI_KEY = "fake-gemini-key-for-tests-0123456789"
FAKE_QDRANT_KEY = "fake-qdrant-key-for-tests-9876543210"


@pytest.fixture
def log_stream(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HYBRID_RAG_GEMINI_API_KEY", FAKE_GEMINI_KEY)
    monkeypatch.setenv("HYBRID_RAG_QDRANT_API_KEY", FAKE_QDRANT_KEY)
    monkeypatch.setenv("HYBRID_RAG_LOG_LEVEL", "DEBUG")
    stream = io.StringIO()
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    configure_logging(load_settings(env_file=None), stream=stream)
    yield stream
    root.handlers[:] = saved_handlers
    root.setLevel(saved_level)


def test_settings_object_is_logged_without_secrets(log_stream: io.StringIO) -> None:
    settings = load_settings(env_file=None)
    logging.getLogger("hybrid_rag.test").info("settings: %r", settings)
    output = log_stream.getvalue()
    assert "settings: Settings(" in output
    assert FAKE_GEMINI_KEY not in output
    assert FAKE_QDRANT_KEY not in output


def test_raw_secret_in_a_message_or_traceback_is_redacted(log_stream: io.StringIO) -> None:
    log = logging.getLogger("hybrid_rag.test")
    log.warning("calling https://api.example.com/?key=%s", FAKE_GEMINI_KEY)
    try:
        raise RuntimeError(f"auth failed for {FAKE_QDRANT_KEY}")
    except RuntimeError:
        log.exception("request failed")
    output = log_stream.getvalue()
    assert FAKE_GEMINI_KEY not in output
    assert FAKE_QDRANT_KEY not in output
    assert output.count(REDACTED) == 2


def test_level_comes_from_settings_and_repeat_calls_do_not_duplicate(
    log_stream: io.StringIO,
) -> None:
    configure_logging(load_settings(env_file=None), stream=log_stream)
    logging.getLogger("hybrid_rag.test").debug("once")
    assert logging.getLogger().level == logging.DEBUG
    assert log_stream.getvalue().count("once") == 1
