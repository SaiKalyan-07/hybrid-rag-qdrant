"""Load the corpus: `data/articles.toml` plus one Markdown file per article."""

from __future__ import annotations

import re
import tomllib
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

from hybrid_rag.models import ARTICLE_ID_PATTERN

SUBJECTS = ("networking", "operating-systems", "databases")
WIKIPEDIA_HOST = "en.wikipedia.org"


class CorpusError(Exception):
    """The manifest and the article files do not match, or one of them is malformed."""


@dataclass(frozen=True)
class Article:
    id: str
    title: str
    subject: str
    revision: int
    text: str
    """The Markdown, with LF line endings."""

    @property
    def source_url(self) -> str:
        """Permanent link to the pinned revision, in the same form as data/SOURCES.md."""
        query = urllib.parse.urlencode(
            {"title": self.title.replace(" ", "_"), "oldid": self.revision}
        )
        return f"https://{WIKIPEDIA_HOST}/w/index.php?{query}"


def normalize_newlines(text: str) -> str:
    """Turn CRLF and lone CR into LF, so a Windows checkout gives the same chunks."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_markdown(path: Path) -> str:
    # utf-8-sig also drops a byte-order mark some Windows editors add.
    return normalize_newlines(path.read_bytes().decode("utf-8-sig"))


def load_articles(data_dir: Path) -> list[Article]:
    """Read `data_dir/articles.toml` and every article it lists, in manifest order.

    Fails if an entry is malformed, a listed file is missing, or an article file is
    not listed in the manifest.
    """
    manifest_path = data_dir / "articles.toml"
    articles_dir = data_dir / "articles"
    try:
        manifest = tomllib.loads(read_markdown(manifest_path))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise CorpusError(f"cannot read {manifest_path}: {exc}") from exc

    problems: list[str] = []
    articles: list[Article] = []
    listed: set[tuple[object, object]] = set()
    for number, entry in enumerate(manifest.get("article", []), start=1):
        article_id = entry.get("id")
        title, subject, revision = entry.get("title"), entry.get("subject"), entry.get("revision")
        where = f"{manifest_path.name}: article {number} ({article_id or '?'})"
        entry_problems = []
        if not isinstance(article_id, str) or not re.match(ARTICLE_ID_PATTERN, article_id):
            entry_problems.append("id must be lowercase words joined by '-'")
        elif any(article_id == listed_id for _, listed_id in listed):
            entry_problems.append("duplicate id")
        listed.add((subject, article_id))
        if not isinstance(title, str) or not title:
            entry_problems.append("missing title")
        if subject not in SUBJECTS:
            entry_problems.append(f"subject must be one of {', '.join(SUBJECTS)}")
        if not isinstance(revision, int) or isinstance(revision, bool) or revision <= 0:
            entry_problems.append("missing or bad revision (the article is not pinned)")
        if entry_problems:
            problems += [f"{where}: {problem}" for problem in entry_problems]
            continue
        path = articles_dir / subject / f"{article_id}.md"
        if not path.is_file():
            problems.append(f"{where}: file not found: {path.relative_to(data_dir).as_posix()}")
            continue
        articles.append(
            Article(
                id=article_id,
                title=title,
                subject=subject,
                revision=revision,
                text=read_markdown(path),
            )
        )

    for path in sorted(articles_dir.rglob("*.md")):
        if (path.parent.name, path.stem) not in listed:
            problems.append(f"not in the manifest: {path.relative_to(data_dir).as_posix()}")
    if not articles and not problems:
        problems.append(f"{manifest_path.name}: no articles listed")
    if problems:
        raise CorpusError("Corpus problems:\n  " + "\n  ".join(problems))
    return articles
