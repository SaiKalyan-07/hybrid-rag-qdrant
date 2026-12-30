import os

import pytest

from hybrid_rag.config import ENV_PREFIX


@pytest.fixture(autouse=True)
def isolated_settings_env(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Keep tests independent of the developer's machine.

    Removes every HYBRID_RAG_* variable and runs each test in an empty folder,
    so a real .env in the repo is never read. Hugging Face downloads are switched
    off: tests use a fake token counter.
    """
    for name in list(os.environ):
        if name.startswith(ENV_PREFIX):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.chdir(tmp_path)
