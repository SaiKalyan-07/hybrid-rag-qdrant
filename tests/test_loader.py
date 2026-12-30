from pathlib import Path

import pytest

from hybrid_rag.indexing.loader import CorpusError, load_articles, normalize_newlines

MANIFEST = """\
cutoff = "2026-12-22T00:00:00Z"

[[article]]
id = "tcp"
title = "Transmission Control Protocol"
subject = "networking"
revision = 1390185319
revision_timestamp = "2026-12-08T00:32:11Z"
fetched = "2026-12-29"

[[article]]
id = "lock"
title = "Lock (computer science)"
subject = "operating-systems"
revision = 1385711276
revision_timestamp = "2026-11-15T00:00:00Z"
fetched = "2026-12-29"
"""


def make_corpus(root: Path, manifest: str = MANIFEST) -> Path:
    data = root / "data"
    (data / "articles" / "networking").mkdir(parents=True)
    (data / "articles" / "operating-systems").mkdir(parents=True)
    (data / "articles.toml").write_text(manifest, encoding="utf-8")
    (data / "articles" / "networking" / "tcp.md").write_bytes(b"# TCP\r\n\r\nLead.\r\n")
    (data / "articles" / "operating-systems" / "lock.md").write_bytes(b"# Lock\n\nText.\n")
    return data


def test_normalize_newlines_turns_crlf_and_cr_into_lf() -> None:
    assert normalize_newlines("a\r\nb\rc\nd") == "a\nb\nc\nd"


def test_articles_load_in_manifest_order_with_lf_line_endings(tmp_path: Path) -> None:
    articles = load_articles(make_corpus(tmp_path))
    assert [a.id for a in articles] == ["tcp", "lock"]
    assert articles[0].text == "# TCP\n\nLead.\n"
    assert all("\r" not in a.text for a in articles)
    assert articles[1].subject == "operating-systems"
    assert articles[1].revision == 1385711276


def test_byte_order_mark_is_dropped(tmp_path: Path) -> None:
    data = make_corpus(tmp_path)
    (data / "articles" / "networking" / "tcp.md").write_bytes(b"\xef\xbb\xbf# TCP\r\n")
    assert load_articles(data)[0].text == "# TCP\n"


def test_source_url_matches_the_sources_file_format(tmp_path: Path) -> None:
    lock = load_articles(make_corpus(tmp_path))[1]
    assert lock.source_url == (
        "https://en.wikipedia.org/w/index.php?title=Lock_%28computer_science%29&oldid=1385711276"
    )


def test_missing_article_file_is_an_error(tmp_path: Path) -> None:
    data = make_corpus(tmp_path)
    (data / "articles" / "networking" / "tcp.md").unlink()
    with pytest.raises(CorpusError, match=r"file not found: articles/networking/tcp\.md"):
        load_articles(data)


def test_article_file_missing_from_the_manifest_is_an_error(tmp_path: Path) -> None:
    data = make_corpus(tmp_path)
    (data / "articles" / "networking" / "udp.md").write_text("# UDP\n", encoding="utf-8")
    with pytest.raises(CorpusError, match=r"not in the manifest: articles/networking/udp\.md"):
        load_articles(data)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('subject = "networking"', 'subject = "physics"', "subject must be one of"),
        ("revision = 1390185319\n", "", "missing or bad revision"),
        ('id = "lock"', 'id = "tcp"', "duplicate id"),
        ('id = "tcp"', 'id = "TCP!"', "id must be lowercase"),
    ],
)
def test_bad_manifest_entries_are_reported(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    data = make_corpus(tmp_path, MANIFEST.replace(old, new, 1))
    with pytest.raises(CorpusError, match=message):
        load_articles(data)


def test_real_manifest_and_files_match() -> None:
    data = Path(__file__).resolve().parents[1] / "data"
    articles = load_articles(data)
    assert len(articles) == 40
    assert {a.subject for a in articles} == {"networking", "operating-systems", "databases"}
