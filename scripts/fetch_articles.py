"""Fetch the pinned English Wikipedia articles and convert them to clean Markdown.

    uv run python scripts/fetch_articles.py            # convert all pinned articles
    uv run python scripts/fetch_articles.py --pin      # first pin unpinned articles
    uv run python scripts/fetch_articles.py --only udp --offline

The manifest `data/articles.toml` lists each article (id, title, subject) and, once
pinned, its revision ID, revision timestamp and the date it was pinned. A normal run
never changes the manifest. `--pin` only fills in articles that have no revision yet,
choosing the revision that was current at the manifest's `cutoff` time.

Network use is limited to two request patterns, both on https://en.wikipedia.org:
  - pinning:  GET /w/api.php?action=query&prop=revisions|info&titles=<title>&rvstart=<cutoff>...
  - fetching: GET /w/rest.php/v1/revision/<revision>/html   (Parsoid HTML)
Requests are sent one at a time with a pause between them. Raw HTML is cached under
.cache/wikipedia/, so a rerun makes no requests, and the same HTML always produces
byte-identical Markdown.
"""

from __future__ import annotations

import argparse
import datetime as dt
import email.utils
import gzip
import importlib.metadata
import json
import re
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from email.message import Message
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, NavigableString, Tag

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "articles.toml"
ARTICLES_DIR = ROOT / "data" / "articles"
CACHE_DIR = ROOT / ".cache" / "wikipedia"

HOST = "en.wikipedia.org"
API_URL = f"https://{HOST}/w/api.php"
REVISION_HTML_URL = f"https://{HOST}/w/rest.php/v1/revision/{{revision}}/html"
REPO_URL = "https://github.com/SaiKalyan-07/hybrid-rag-qdrant"

SUBJECTS = ("networking", "operating-systems", "databases")
PAUSE_SECONDS = 1.0
TIMEOUT_SECONDS = 30
MAX_ATTEMPTS = 5
BACKOFF_BASE_SECONDS = 5.0
MAX_RETRY_AFTER_SECONDS = 300.0
RETRY_STATUSES = frozenset({429, 503})

MAX_TABLE_COLUMNS = 6
MAX_TABLE_BODY_ROWS = 20
MAX_TABLE_CELL_CHARS = 300

DROP_SECTION_TITLES = frozenset(
    {
        "see also",
        "notes",
        "references",
        "citations",
        "sources",
        "footnotes",
        "further reading",
        "bibliography",
        "external links",
        "notes and references",
        "references and notes",
        "explanatory notes",
        "general references",
        "works cited",
    }
)

# Elements removed before conversion, with everything inside them.
DROP_SELECTORS = ", ".join(
    [
        "style, script, link, meta, noscript, template",
        # references and [n] markers, plus [citation needed]-style tags
        "sup.mw-ref, sup.reference, .mw-references-wrap, ol.references",
        '[typeof~="mw:Extension/references"], .mw-cite-backlink, .noprint',
        # hatnotes, navigation, infoboxes, maintenance banners
        '[role="note"], .hatnote, .dablink, [role="navigation"], .navbox, .navbox-styles',
        ".vertical-navbox, .sidebar, .infobox, .metadata, .ambox, .ombox, .tmbox, .imbox",
        ".cmbox, .fmbox, .mbox-small, .sistersitebox, .side-box, .portalbox",
        # images, figures and captions
        'figure, [typeof^="mw:File"], img, .gallery, .thumb, audio, video',
        ".mw-editsection, .mw-empty-elt, .shortdescription",
    ]
)

BLOCK_TAGS = frozenset(
    {
        "address", "article", "aside", "blockquote", "body", "center", "dd", "div", "dl",
        "dt", "figure", "footer", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr",
        "li", "main", "ol", "p", "pre", "section", "table", "ul",
    }
)  # fmt: skip
CODE_TAGS = frozenset({"code", "kbd", "samp", "tt"})
HEADING = re.compile(r"^h[1-6]$")
ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
TIMESTAMP_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class FetchError(RuntimeError):
    """A request failed, was refused, or returned something unexpected."""


# --------------------------------------------------------------------------- network


def user_agent() -> str:
    try:
        version = importlib.metadata.version("hybrid-rag")
    except importlib.metadata.PackageNotFoundError:
        version = "0.0.0"
    python = f"{sys.version_info.major}.{sys.version_info.minor}"
    return f"hybrid-rag-qdrant/{version} ({REPO_URL}) Python-urllib/{python}"


def check_url(url: str) -> None:
    """Refuse any URL that is not https on en.wikipedia.org."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or parts.hostname != HOST or parts.port not in (None, 443):
        raise FetchError(f"refusing to contact {url!r}: only https://{HOST} is allowed")


class SameHostRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only if it stays on https://en.wikipedia.org."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        newurl = urllib.parse.urljoin(req.full_url, newurl)
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def retry_after_seconds(value: str | None, now: dt.datetime | None = None) -> float | None:
    """Parse a Retry-After header (seconds or an HTTP date)."""
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.UTC)
    now = now or dt.datetime.now(dt.UTC)
    return max(0.0, (when - now).total_seconds())


@dataclass
class Response:
    body: bytes
    headers: Message


class Client:
    """Sends one request at a time, pauses between requests, retries 429 and 503."""

    def __init__(
        self,
        opener: Any = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        pause: float = PAUSE_SECONDS,
        log: Callable[[str], None] = lambda message: print(message, file=sys.stderr),
    ) -> None:
        self._opener = opener or urllib.request.build_opener(SameHostRedirectHandler)
        self._sleep = sleep
        self._clock = clock
        self._pause = pause
        self._log = log
        self._last_request: float | None = None
        self.request_count = 0

    def _wait_turn(self) -> None:
        if self._last_request is not None:
            remaining = self._pause - (self._clock() - self._last_request)
            if remaining > 0:
                self._sleep(remaining)
        self._last_request = self._clock()

    def _retry_delay(self, attempt: int, retry_after: str | None, what: str) -> float:
        delay = retry_after_seconds(retry_after)
        if delay is None:
            delay = BACKOFF_BASE_SECONDS * 2 ** (attempt - 1)
        elif delay > MAX_RETRY_AFTER_SECONDS:
            raise FetchError(f"{what}: server asked to wait {delay:.0f}s; try again later")
        self._log(f"  {what}; retry {attempt}/{MAX_ATTEMPTS - 1} in {delay:.0f}s")
        return delay

    def get(self, url: str) -> Response:
        check_url(url)
        request = urllib.request.Request(
            url, headers={"User-Agent": user_agent(), "Accept-Encoding": "gzip"}
        )
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._wait_turn()
            self.request_count += 1
            try:
                with self._opener.open(request, timeout=TIMEOUT_SECONDS) as response:
                    body = response.read()
                    headers = response.headers
                    check_url(response.geturl())
            except urllib.error.HTTPError as exc:
                if exc.code not in RETRY_STATUSES or attempt == MAX_ATTEMPTS:
                    raise FetchError(f"HTTP {exc.code} for {url}") from None
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                self._sleep(self._retry_delay(attempt, retry_after, f"HTTP {exc.code}"))
                continue
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt == MAX_ATTEMPTS:
                    raise FetchError(f"network error for {url}: {exc}") from None
                self._sleep(self._retry_delay(attempt, None, f"network error ({exc})"))
                continue
            if headers.get("Content-Encoding", "").lower() == "gzip":
                body = gzip.decompress(body)
            return Response(body, headers)
        raise AssertionError("unreachable")

    def get_json(self, params: dict[str, str]) -> dict[str, Any]:
        """Action API GET with format=json, formatversion=2 and maxlag=5."""
        query = {**params, "format": "json", "formatversion": "2", "maxlag": "5"}
        url = f"{API_URL}?{urllib.parse.urlencode(query)}"
        for attempt in range(1, MAX_ATTEMPTS + 1):
            response = self.get(url)
            data = json.loads(response.body)
            error = data.get("error")
            if not error:
                return data
            if error.get("code") != "maxlag" or attempt == MAX_ATTEMPTS:
                raise FetchError(f"API error {error.get('code')}: {error.get('info')}")
            self._sleep(self._retry_delay(attempt, response.headers.get("Retry-After"), "maxlag"))
        raise AssertionError("unreachable")


def pin_revision(client: Client, title: str, cutoff: str) -> tuple[int, str]:
    """Return (revision ID, timestamp) of `title` as it was at `cutoff`."""
    data = client.get_json(
        {
            "action": "query",
            "prop": "revisions|info",
            "titles": title,
            "rvlimit": "1",
            "rvdir": "older",
            "rvstart": cutoff,
            "rvprop": "ids|timestamp",
        }
    )
    pages = data.get("query", {}).get("pages", [])
    if len(pages) != 1:
        raise FetchError(f"{title!r}: expected one page, got {len(pages)}")
    page = pages[0]
    if page.get("missing") or page.get("invalid"):
        raise FetchError(f"{title!r}: page does not exist")
    if page.get("title") != title:
        raise FetchError(f"{title!r}: Wikipedia calls it {page.get('title')!r}; fix the manifest")
    if page.get("redirect"):
        raise FetchError(f"{title!r} is a redirect; use the target title in the manifest")
    revisions = page.get("revisions") or []
    if not revisions:
        raise FetchError(f"{title!r}: no revision at or before {cutoff}")
    return int(revisions[0]["revid"]), str(revisions[0]["timestamp"])


def check_parsoid(html: str, revision: int) -> str:
    """Check that `html` is Parsoid output for `revision`; return its HTML spec version."""
    head = BeautifulSoup(html[:20_000], "html.parser")
    meta = head.find("meta", attrs={"property": "mw:htmlVersion"})
    if not isinstance(meta, Tag) or not meta.get("content"):
        raise FetchError(f"revision {revision}: response is not Parsoid HTML (no mw:htmlVersion)")
    root = head.find("html")
    about = str(root.get("about", "")) if isinstance(root, Tag) else ""
    if not about.endswith(f"/revision/{revision}"):
        raise FetchError(f"revision {revision}: HTML is for {about or 'an unknown revision'}")
    return str(meta["content"])


def revision_html(client: Client | None, revision: int, cache_dir: Path) -> tuple[str, bool]:
    """Return (HTML, fetched) for a revision, from the cache or the network."""
    path = cache_dir / f"{revision}.html"
    if path.is_file():
        html = path.read_bytes().decode("utf-8")
        check_parsoid(html, revision)
        return html, False
    if client is None:
        raise FetchError(f"revision {revision} is not cached and --offline was given")
    body = client.get(REVISION_HTML_URL.format(revision=revision)).body
    html = body.decode("utf-8")
    check_parsoid(html, revision)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return html, True


# -------------------------------------------------------------------------- manifest


@dataclass
class Article:
    id: str
    title: str
    subject: str
    revision: int | None = None
    revision_timestamp: str | None = None
    fetched: str | None = None

    @property
    def pinned(self) -> bool:
        return self.revision is not None

    def output_path(self, articles_dir: Path = ARTICLES_DIR) -> Path:
        return articles_dir / self.subject / f"{self.id}.md"


@dataclass
class Manifest:
    cutoff: str
    articles: list[Article] = field(default_factory=list)


_ARTICLE_KEYS = {"id", "title", "subject", "revision", "revision_timestamp", "fetched"}
_PIN_KEYS = ("revision", "revision_timestamp", "fetched")


def load_manifest(path: Path) -> Manifest:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    cutoff = data.get("cutoff", "")
    if not isinstance(cutoff, str) or not TIMESTAMP_PATTERN.match(cutoff):
        problems.append("cutoff must look like 2026-12-22T00:00:00Z")
    articles: list[Article] = []
    seen: set[str] = set()
    for i, entry in enumerate(data.get("article", []), start=1):
        where = f"article {i} ({entry.get('id', '?')})"
        if unknown := set(entry) - _ARTICLE_KEYS:
            problems.append(f"{where}: unknown keys {sorted(unknown)}")
        if not ID_PATTERN.match(str(entry.get("id", ""))):
            problems.append(f"{where}: id must be lowercase words joined by '-'")
        if entry.get("id") in seen:
            problems.append(f"{where}: duplicate id")
        seen.add(entry.get("id", ""))
        if not entry.get("title"):
            problems.append(f"{where}: missing title")
        if entry.get("subject") not in SUBJECTS:
            problems.append(f"{where}: subject must be one of {', '.join(SUBJECTS)}")
        present = [key in entry for key in _PIN_KEYS]
        if any(present) and not all(present):
            problems.append(f"{where}: revision, revision_timestamp and fetched go together")
        if "revision_timestamp" in entry and not TIMESTAMP_PATTERN.match(
            str(entry["revision_timestamp"])
        ):
            problems.append(f"{where}: bad revision_timestamp")
        if "fetched" in entry and not DATE_PATTERN.match(str(entry["fetched"])):
            problems.append(f"{where}: fetched must be a date like 2026-12-29")
        if not problems:
            articles.append(Article(**entry))
    if problems:
        raise ValueError(f"{path}:\n  " + "\n  ".join(problems))
    return Manifest(cutoff=cutoff, articles=articles)


def _toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def dump_manifest(manifest: Manifest) -> str:
    lines = [
        "# Articles in the corpus, pinned to English Wikipedia revisions.",
        "# Written by scripts/fetch_articles.py --pin; a normal run never changes it.",
        "# cutoff: each article is pinned to the revision that was current at this time.",
        f"cutoff = {_toml_string(manifest.cutoff)}",
    ]
    for article in manifest.articles:
        lines += [
            "",
            "[[article]]",
            f"id = {_toml_string(article.id)}",
            f"title = {_toml_string(article.title)}",
            f"subject = {_toml_string(article.subject)}",
        ]
        if article.pinned:
            lines += [
                f"revision = {article.revision}",
                f"revision_timestamp = {_toml_string(str(article.revision_timestamp))}",
                f"fetched = {_toml_string(str(article.fetched))}",
            ]
    return "\n".join(lines) + "\n"


def pin_articles(
    manifest: Manifest, articles: Iterable[Article], client: Client, today: str
) -> list[Article]:
    """Pin the unpinned articles among `articles`. Existing pins are never changed."""
    newly_pinned = []
    for article in articles:
        if article.pinned:
            continue
        revision, timestamp = pin_revision(client, article.title, manifest.cutoff)
        article.revision, article.revision_timestamp, article.fetched = revision, timestamp, today
        newly_pinned.append(article)
    return newly_pinned


# ------------------------------------------------------------------------- converter


@dataclass(frozen=True)
class DroppedTable:
    section: str
    caption: str
    rows: int
    columns: int
    reason: str


@dataclass
class Conversion:
    markdown: str
    dropped_tables: list[DroppedTable]


def convert(html: str, title: str) -> Conversion:
    """Convert Parsoid HTML to Markdown. Deterministic: same input, same bytes."""
    soup = BeautifulSoup(html, "html.parser")
    body = soup.body or soup
    _replace_math(soup, body)
    for element in body.select(DROP_SELECTORS):
        if not element.decomposed:
            element.decompose()
    _drop_sections(body)
    converter = _Converter()
    blocks = [b.strip("\n") for b in converter.blocks(body)]
    text = "\n\n".join([f"# {_clean(title)}", *[b for b in blocks if b]])
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return Conversion(text.strip("\n") + "\n", converter.dropped)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _latex(element: Tag) -> str:
    math = element if element.name == "math" else element.find("math")
    alt = math.get("alttext") if isinstance(math, Tag) else None
    if not alt:
        img = element.find("img")
        alt = img.get("alt") if isinstance(img, Tag) else None
    latex = _clean(str(alt or ""))
    match = re.fullmatch(r"\{\\(?:displaystyle|textstyle)\s*(.*)\}", latex, re.S)
    return match.group(1).strip() if match else latex


def _replace_math(soup: BeautifulSoup, body: Tag) -> None:
    """Replace rendered math with its LaTeX source as inline code."""
    for element in [*body.select(".mwe-math-element"), *body.find_all("math")]:
        if element.decomposed or element.parent is None:
            continue
        latex = _latex(element)
        if not latex:
            element.decompose()
            continue
        code = soup.new_tag("code")
        code.string = latex
        if "mwe-math-element-block" in (element.get("class") or []):
            paragraph = soup.new_tag("p")
            paragraph.append(code)
            element.replace_with(paragraph)
        else:
            element.replace_with(code)


def _heading_title(heading: Tag) -> str:
    return _clean(heading.get_text()).lower()


def _drop_sections(body: Tag) -> None:
    for heading in body.find_all(HEADING):
        if heading.decomposed or _heading_title(heading) not in DROP_SECTION_TITLES:
            continue
        parent = heading.parent
        first = parent.find(True, recursive=False) if parent else None
        if parent is not None and parent.name == "section" and first is heading:
            parent.decompose()
            continue
        level = int(heading.name[1])
        sibling = heading.next_sibling
        heading.decompose()
        while sibling is not None:
            following = sibling.next_sibling
            is_heading = isinstance(sibling, Tag) and HEADING.match(sibling.name)
            if is_heading and int(sibling.name[1]) <= level:
                break
            sibling.extract()
            sibling = following


def _code_span(text: str) -> str:
    text = _clean(text)
    if not text:
        return ""
    return f"`` {text} ``" if "`" in text else f"`{text}`"


def _escape_block_start(text: str) -> str:
    """Stop a paragraph from being read as a heading, list or quote."""
    if re.match(r"(#{1,6}|[-+*]|>)(\s|$)", text):
        return "\\" + text
    match = re.match(r"(\d+)([.)])(\s|$)", text)
    if match:
        return f"{match.group(1)}\\{text[len(match.group(1)) :]}"
    return text


def _span(cell: Tag, name: str) -> int:
    match = re.match(r"\d+", str(cell.get(name, "1")))
    return min(max(int(match.group()), 1), 50) if match else 1


class _Converter:
    def __init__(self) -> None:
        self.dropped: list[DroppedTable] = []
        self.section: list[str] = []

    # --- inline

    def inline(self, node: Tag) -> str:
        name = node.name
        if name in CODE_TAGS:
            return _code_span(node.get_text())
        if name == "br":
            return " "
        if name in ("sup", "sub"):
            text = _clean(self.inline_children(node))
            return f"{'^' if name == 'sup' else '_'}{text}" if text else ""
        if name in BLOCK_TAGS:
            return f" {self.inline_children(node)} "
        return self.inline_children(node)

    def inline_children(self, node: Tag) -> str:
        parts = []
        for child in node.children:
            if isinstance(child, Tag):
                parts.append(self.inline(child))
            elif type(child) is NavigableString:
                parts.append(str(child))
        return "".join(parts)

    # --- blocks

    def blocks(self, node: Tag) -> list[str]:
        out: list[str] = []
        pending: list[str] = []

        def flush() -> None:
            text = _clean("".join(pending))
            pending.clear()
            if text:
                out.append(_escape_block_start(text))

        for child in node.children:
            if isinstance(child, Tag):
                if child.name in BLOCK_TAGS:
                    flush()
                    out.extend(self.block(child))
                else:
                    pending.append(self.inline(child))
            elif type(child) is NavigableString:
                pending.append(str(child))
        flush()
        return out

    def block(self, node: Tag) -> list[str]:
        name = node.name
        if HEADING.match(name):
            return self.heading(node)
        if name == "p":
            text = _clean(self.inline_children(node))
            return [_escape_block_start(text)] if text else []
        if name in ("ul", "ol"):
            text = self.list_block(node, "")
            return [text] if text else []
        if name == "pre":
            return self.code_block(node, "")
        if name == "table":
            return self.table(node)
        if name == "dt":
            text = _clean(self.inline_children(node))
            return [f"**{text}**"] if text else []
        if name == "blockquote":
            inner = "\n\n".join(self.blocks(node))
            return [">" + f" {line}".rstrip() for line in inner.split("\n")] if inner else []
        if name == "hr":
            return []
        if name == "section":
            # Parsoid nests a subsection's <section> inside its parent's; restore the
            # heading path on the way out so later content is placed correctly.
            saved = self.section
            out = self.blocks(node)
            self.section = saved
            return out
        if name == "div" and "mw-highlight" in (node.get("class") or []):
            pre = node.find("pre")
            if isinstance(pre, Tag):
                classes = " ".join(node.get("class") or [])
                language = re.search(r"mw-highlight-lang-([\w+#-]+)", classes)
                return self.code_block(pre, language.group(1) if language else "")
        return self.blocks(node)

    def heading(self, node: Tag) -> list[str]:
        text = _clean(self.inline_children(node))
        if not text:
            return []
        level = max(int(node.name[1]), 2)
        self.section = [*self.section[: level - 2], text]
        if level == 2:
            return [f"## {text}"]
        if level == 3:
            return [f"### {text}"]
        return [f"**{text}**"]

    def code_block(self, pre: Tag, language: str) -> list[str]:
        text = pre.get_text().replace("\r\n", "\n").replace("\r", "\n")
        lines = [line.rstrip() for line in text.split("\n")]
        while lines and not lines[0]:
            lines.pop(0)
        while lines and not lines[-1]:
            lines.pop()
        if not lines:
            return []
        code = "\n".join(lines)
        fence = "```"
        while fence in code:
            fence += "`"
        return [f"{fence}{language}\n{code}\n{fence}"]

    def list_block(self, node: Tag, indent: str) -> str:
        ordered = node.name == "ol"
        start = re.match(r"\d+", str(node.get("start", "1")))
        number = int(start.group()) if start else 1
        lines = []
        for item in node.find_all("li", recursive=False):
            nested = [c for c in item.children if isinstance(c, Tag) and c.name in ("ul", "ol")]
            parts = []
            for child in item.children:
                if isinstance(child, Tag) and child not in nested:
                    parts.append(self.inline(child))
                elif type(child) is NavigableString:
                    parts.append(str(child))
            text = _clean("".join(parts))
            marker = f"{number}." if ordered else "-"
            number += 1
            if not text and not nested:
                continue
            lines.append(f"{indent}{marker} {text}".rstrip())
            for sub in nested:
                sub_text = self.list_block(sub, indent + " " * (len(marker) + 1))
                if sub_text:
                    lines.append(sub_text)
        return "\n".join(lines)

    def table(self, node: Tag) -> list[str]:
        caption_tag = node.find("caption", recursive=False)
        caption = _clean(self.inline_children(caption_tag)) if caption_tag else ""
        rows = [tr for tr in node.find_all("tr") if tr.find_parent("table") is node]
        grid = self.table_grid(rows)
        columns = max((len(row) for row in grid), default=0)
        reason = ""
        if "wikitable" not in (node.get("class") or []):
            reason = "not a wikitable"
        elif node.find("table") is not None:
            reason = "contains a nested table"
        elif columns > MAX_TABLE_COLUMNS:
            reason = f"more than {MAX_TABLE_COLUMNS} columns"
        elif len(grid) - 1 > MAX_TABLE_BODY_ROWS:
            reason = f"more than {MAX_TABLE_BODY_ROWS} body rows"
        elif any(len(cell) > MAX_TABLE_CELL_CHARS for row in grid for cell in row):
            reason = f"a cell over {MAX_TABLE_CELL_CHARS} characters"
        if reason:
            section = " > ".join(self.section) or "(lead)"
            self.dropped.append(DroppedTable(section, caption, len(grid), columns, reason))
            return []
        if not grid:
            return []
        grid = [row + [""] * (columns - len(row)) for row in grid]
        lines = ["| " + " | ".join(grid[0]) + " |", "|" + "|".join(["---"] * columns) + "|"]
        lines += ["| " + " | ".join(row) + " |" for row in grid[1:]]
        table = "\n".join(lines)
        return [f"Table: {caption}", table] if caption else [table]

    def table_grid(self, rows: list[Tag]) -> list[list[str]]:
        """Cell texts row by row, with rowspan and colspan cells repeated."""
        grid: list[list[str]] = []
        carried: dict[int, tuple[int, str]] = {}  # column -> (rows left, text)
        for tr in rows:
            cells = iter(tr.find_all(["th", "td"], recursive=False))
            row: list[str] = []
            column = 0
            while True:
                if column in carried:
                    left, text = carried.pop(column)
                    if left > 1:
                        carried[column] = (left - 1, text)
                    row.append(text)
                    column += 1
                    continue
                cell = next(cells, None)
                if cell is None:
                    if any(c > column for c in carried):
                        row.append("")
                        column += 1
                        continue
                    break
                text = _clean(self.inline_children(cell)).replace("|", "\\|")
                rowspan = _span(cell, "rowspan")
                for _ in range(_span(cell, "colspan")):
                    row.append(text)
                    if rowspan > 1:
                        carried[column] = (rowspan - 1, text)
                    column += 1
            if row:
                grid.append(row)
        return grid


# ------------------------------------------------------------------------ validation

_FENCED_CODE = re.compile(r"^(`{3,}|~{3,}).*?^\1[ \t]*$", re.M | re.S)
_INLINE_CODE = re.compile(r"(`+).+?\1")
_REF_MARKER = re.compile(r"\[\d+\]")


def check_markdown(markdown: str) -> list[str]:
    """Return problems with a converted article (empty if it looks right)."""
    problems = []
    if not markdown.startswith("# "):
        problems.append("does not start with a '# ' title")
    if not re.search(r"^## ", markdown, re.M):
        problems.append("has no '## ' heading")
    prose = _INLINE_CODE.sub("", _FENCED_CODE.sub("", markdown))
    if markers := sorted(set(_REF_MARKER.findall(prose))):
        problems.append(f"has [n] markers outside code: {', '.join(markers[:5])}")
    if "\r" in markdown:
        problems.append("contains CR characters")
    if any(line != line.rstrip() for line in markdown.split("\n")):
        problems.append("has trailing whitespace")
    if not markdown.endswith("\n") or markdown.endswith("\n\n"):
        problems.append("does not end with exactly one newline")
    return problems


# ------------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pin", action="store_true", help="pin unpinned articles first")
    parser.add_argument("--only", nargs="+", metavar="ID", help="process only these ids")
    parser.add_argument("--offline", action="store_true", help="use cached HTML only")
    args = parser.parse_args(argv)
    if args.pin and args.offline:
        parser.error("--pin needs the network; do not combine it with --offline")

    manifest = load_manifest(MANIFEST_PATH)
    selected = manifest.articles
    if args.only:
        known = {a.id for a in manifest.articles}
        if unknown := sorted(set(args.only) - known):
            parser.error(f"unknown article ids: {', '.join(unknown)}")
        selected = [a for a in manifest.articles if a.id in args.only]

    client = None if args.offline else Client()
    try:
        if args.pin and client is not None:
            today = dt.datetime.now(dt.UTC).date().isoformat()
            newly_pinned = pin_articles(manifest, selected, client, today)
            for article in newly_pinned:
                print(f"pinned    {article.id}: revision {article.revision} ({article.title})")
            if newly_pinned:
                MANIFEST_PATH.write_bytes(dump_manifest(manifest).encode("utf-8"))

        failures = 0
        for article in selected:
            if not article.pinned:
                print(f"skip    {article.id}: not pinned (run with --pin)")
                failures += 1
                continue
            assert article.revision is not None
            html, fetched = revision_html(client, article.revision, CACHE_DIR)
            result = convert(html, article.title)
            path = article.output_path()
            data = result.markdown.encode("utf-8")
            changed = not path.is_file() or path.read_bytes() != data
            if changed:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            source = "fetched" if fetched else "cached"
            status = "written" if changed else "unchanged"
            rel = path.relative_to(ROOT).as_posix()
            print(f"{status:9} {rel} ({len(data):,} bytes, revision {article.revision}, {source})")
            for table in result.dropped_tables:
                print(
                    f"  dropped table | {article.id} | section: {table.section} | "
                    f"caption: {table.caption or '(none)'} | "
                    f"{table.rows} rows x {table.columns} cols | {table.reason}"
                )
            for problem in check_markdown(result.markdown):
                print(f"  PROBLEM: {problem}")
                failures += 1
    except FetchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if client is not None:
            print(f"requests sent: {client.request_count}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
