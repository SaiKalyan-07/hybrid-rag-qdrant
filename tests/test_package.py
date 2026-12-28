import hybrid_rag


def test_package_imports_and_has_version() -> None:
    assert hybrid_rag.__version__ == "0.1.0"
