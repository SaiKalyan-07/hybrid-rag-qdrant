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
SOURCES_PATH = ROOT / "data" / "SOURCES.md"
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
# Tables with this many columns are bit-layout diagrams (one column per bit): dropped.
BIT_LAYOUT_MIN_COLUMNS = 32
# Captions of layout-only diagrams drawn as tables (B-tree node layouts): dropped.
LAYOUT_DIAGRAM_CAPTIONS = frozenset(
    {"Internal node structure", "Internal node pointer structure", "Leaf node structure"}
)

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


# --------------------------------------------------------------------------- sources

LICENCE_NAME = "CC BY-SA 4.0"
LICENCE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"


def _page_url(title: str, **params: str) -> str:
    query = urllib.parse.urlencode({"title": title.replace(" ", "_"), **params})
    return f"https://{HOST}/w/index.php?{query}"


def render_sources(manifest: Manifest) -> str:
    """data/SOURCES.md: attribution for every pinned article, built from the manifest."""
    lines = [
        "# Sources",
        "",
        "The files in `data/articles/` are adapted from articles on the English Wikipedia",
        f"(<https://{HOST}/>), written by Wikipedia contributors and licensed under",
        f"[{LICENCE_NAME}]({LICENCE_URL}). Each file comes from the pinned revision listed",
        "below. The authors of each article are listed on its history page.",
        "",
        "**The text was modified.** It was converted from HTML to Markdown. References,",
        "citation markers, infoboxes, navigation boxes, hatnotes, images and captions,",
        "bit-layout and other layout-only diagrams, and the See also, Notes, References,",
        "Further reading and External links sections were removed. Tables that are too large",
        "for a Markdown table were converted to lists with one item per row, keyed by the",
        "column headers. Mathematical formulas were replaced by their LaTeX source.",
        "",
        "The modified text is shared under the same licence; see [LICENSE](LICENSE).",
        "This licence applies to the article text only. The code in this repository is MIT",
        "licensed (see the repository's root `LICENSE`).",
        "",
        "| File | Article | Revision | Revision date | History | Fetched | Licence |",
        "|---|---|---|---|---|---|---|",
    ]
    for a in manifest.articles:
        if not a.pinned:
            continue
        revision = f"[{a.revision}]({_page_url(a.title, oldid=str(a.revision))})"
        history = f"[history]({_page_url(a.title, action='history')})"
        lines.append(
            f"| `{a.subject}/{a.id}.md` | {a.title} | {revision} | "
            f"{str(a.revision_timestamp)[:10]} | {history} | {a.fetched} | {LICENCE_NAME} |"
        )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------- converter


@dataclass(frozen=True)
class TableReport:
    """A table that was dropped, or converted to a list, and why."""

    section: str
    caption: str
    rows: int
    columns: int
    reason: str


@dataclass
class Conversion:
    markdown: str
    dropped_tables: list[TableReport]
    listed_tables: list[TableReport] = field(default_factory=list)


@dataclass(frozen=True)
class _Cell:
    text: str  # inline Markdown, not yet escaped for pipe tables
    header: bool = False
    code: tuple[str, str] | None = None  # (language, code) of a multi-line code block


def convert(html: str, title: str) -> Conversion:
    """Convert Parsoid HTML to Markdown. Deterministic: same input, same bytes."""
    soup = BeautifulSoup(html, "html.parser")
    body = soup.body or soup
    _replace_math(soup, body)
    for element in body.select(DROP_SELECTORS):
        if not element.decomposed:
            element.decompose()
    _drop_sections(body)
    _drop_footnote_labels(body)
    converter = _Converter()
    blocks = [b.strip("\n") for b in converter.blocks(body)]
    text = "\n\n".join([f"# {_clean(title)}", *[b for b in blocks if b]])
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return Conversion(text.strip("\n") + "\n", converter.dropped, converter.listed)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u00ad", "")).strip()


def _math_data(element: Tag) -> dict[str, Any]:
    """The Parsoid `data-mw` JSON of a math element ({} if absent or invalid)."""
    for node in (element, element.find("math")):
        if isinstance(node, Tag) and node.get("data-mw"):
            try:
                data = json.loads(str(node["data-mw"]))
            except json.JSONDecodeError:
                return {}
            return data if isinstance(data, dict) else {}
    return {}


def _latex(element: Tag) -> str:
    """LaTeX source of a math element.

    Tried in order: Parsoid's `data-mw` source, the MathML `alttext`, the fallback
    image's `alt`, and last the visible MathML text, so a formula is never lost.
    """
    source = _math_data(element).get("body", {}).get("extsrc")
    if not source:
        math = element if element.name == "math" else element.find("math")
        source = math.get("alttext") if isinstance(math, Tag) else None
    if not source:
        img = element.find("img")
        source = img.get("alt") if isinstance(img, Tag) else None
    latex = _clean(str(source or ""))
    match = re.fullmatch(r"\{\\(?:displaystyle|textstyle)\s*(.*)\}", latex, re.S)
    if match:
        latex = match.group(1).strip()
    return latex or _clean(element.get_text())


def _is_block_math(element: Tag) -> bool:
    if "mwe-math-element-block" in (element.get("class") or []):
        return True
    return _math_data(element).get("attrs", {}).get("display") == "block"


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
        if _is_block_math(element):
            paragraph = soup.new_tag("p")
            paragraph.append(code)
            element.replace_with(paragraph)
        else:
            element.replace_with(code)


def _heading_title(heading: Tag) -> str:
    return _clean(heading.get_text()).lower()


def _drop_footnote_labels(body: Tag) -> None:
    """Remove a bold-only paragraph like `<p><b>Notes</b></p>` left under a table.

    Such a label introduced footnotes that are removed with the references, so on
    its own it is noise. Only a paragraph (or definition term) whose whole content
    is one bold element naming a dropped section matches; running text never does.
    """
    for label in body.find_all(["p", "dt"]):
        if label.decomposed:
            continue
        children = [
            c
            for c in label.children
            if isinstance(c, Tag) or (type(c) is NavigableString and c.strip())
        ]
        if len(children) != 1:
            continue
        only = children[0]
        is_bold = isinstance(only, Tag) and only.name in ("b", "strong")
        is_plain_term = label.name == "dt" and not isinstance(only, Tag)  # dt renders bold
        if (is_bold or is_plain_term) and _heading_title(label) in DROP_SECTION_TITLES:
            label.decompose()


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


def _is_highlight(node: Tag) -> bool:
    return node.name == "div" and "mw-highlight" in (node.get("class") or [])


def _highlight_language(node: Tag) -> str:
    language = re.search(r"mw-highlight-lang-([\w+#-]+)", " ".join(node.get("class") or []))
    return language.group(1) if language else ""


def _code_text(pre: Tag) -> str:
    """Text of a code block: line endings normalised, trailing spaces and blank edges removed."""
    text = pre.get_text().replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _fenced(code: str, language: str) -> str:
    fence = "```"
    while fence in code:
        fence += "`"
    return f"{fence}{language}\n{code}\n{fence}"


def _pipe_row(texts: list[str]) -> str:
    return "| " + " | ".join(text.replace("|", "\\|") for text in texts) + " |"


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
        self.dropped: list[TableReport] = []
        self.listed: list[TableReport] = []
        self.section: list[str] = []

    # --- inline

    def inline(self, node: Tag) -> str:
        name = node.name
        if name in CODE_TAGS or name == "pre" or _is_highlight(node):
            return _code_span(node.get_text())
        if name in ("ul", "ol"):  # a list inside a table cell: ": first; second"
            items = [_clean(self.inline(li)) for li in node.find_all("li", recursive=False)]
            joined = ""
            for item in (i for i in items if i):
                if joined:
                    joined += " " if joined[-1] in ".!?;:" else "; "
                joined += item
            return f": {joined} " if joined else ""
        if name == "table":  # a table inside a table cell: its cell texts, comma-separated
            cells = [
                _clean(self.inline_children(cell))
                for cell in node.find_all(["th", "td"])
                if cell.find_parent("table") is node
            ]
            return " " + ", ".join(c for c in cells if c) + " "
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
        if _is_highlight(node):
            pre = node.find("pre")
            if isinstance(pre, Tag):
                return self.code_block(pre, _highlight_language(node))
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
        code = _code_text(pre)
        return [_fenced(code, language)] if code else []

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
        """Render a table as a Markdown table, a list with one item per row, or nothing.

        - A non-wikitable table that holds other tables is a layout wrapper: its cells
          are rendered in order, so the tables inside are converted one by one.
        - Bit layouts, layout-only diagrams and header-less layout tables are dropped.
        - A data table that fits the size rule becomes a Markdown table; any other data
          table becomes a list, one item per row, keyed by the column headers.
        """
        caption_tag = node.find("caption", recursive=False)
        caption = _clean(self.inline_children(caption_tag)) if caption_tag else ""
        is_wikitable = "wikitable" in (node.get("class") or [])
        rows = [tr for tr in node.find_all("tr") if tr.find_parent("table") is node]
        has_inner_table = any(t.find_parent("table") is node for t in node.find_all("table"))
        if has_inner_table and not is_wikitable:
            return self.unwrap_table(rows, caption)

        grid = self.table_grid(rows)
        columns = max((len(row) for row in grid), default=0)
        grid = [row + [_Cell("")] * (columns - len(row)) for row in grid]
        header_rows = 0
        while header_rows < len(grid) and all(cell.header for cell in grid[header_rows]):
            header_rows += 1
        if grid and header_rows == len(grid):  # all header cells: treat only the first as header
            header_rows = 1
        section = " > ".join(self.section) or "(lead)"

        reason = ""
        if columns >= BIT_LAYOUT_MIN_COLUMNS:
            reason = "bit layout"
        elif caption in LAYOUT_DIAGRAM_CAPTIONS:
            reason = "layout diagram"
        elif not is_wikitable and header_rows == 0:
            reason = "layout table without a header row"
        if reason:
            self.dropped.append(TableReport(section, caption, len(grid), columns, reason))
            return []
        if not grid:
            return []

        keys = self.column_keys(grid[:header_rows], columns)
        body = grid[header_rows:] if header_rows else grid[1:]
        too_big = ""
        if columns > MAX_TABLE_COLUMNS:
            too_big = f"more than {MAX_TABLE_COLUMNS} columns"
        elif len(body) > MAX_TABLE_BODY_ROWS:
            too_big = f"more than {MAX_TABLE_BODY_ROWS} body rows"
        elif any(len(cell.text) > MAX_TABLE_CELL_CHARS for row in grid for cell in row):
            too_big = f"a cell over {MAX_TABLE_CELL_CHARS} characters"
        elif any(cell.code for row in grid for cell in row):
            too_big = "multi-line code in a cell"
        intro = [f"Table: {caption}"] if caption else []
        if too_big:
            self.listed.append(TableReport(section, caption, len(grid), columns, too_big))
            items = self.table_items(keys if header_rows else None, grid[header_rows:])
            return [*intro, items] if items else intro

        header = keys if header_rows else [cell.text for cell in grid[0]]
        lines = [_pipe_row(header), "|" + "|".join(["---"] * columns) + "|"]
        lines += [_pipe_row([cell.text for cell in row]) for row in body]
        return [*intro, "\n".join(lines)]

    def unwrap_table(self, rows: list[Tag], caption: str) -> list[str]:
        out = [f"Table: {caption}"] if caption else []
        for tr in rows:
            for cell in tr.find_all(["th", "td"], recursive=False):
                out.extend(self.blocks(cell))
        return out

    @staticmethod
    def column_keys(header_rows: list[list[_Cell]], columns: int) -> list[str]:
        """One key per column, combining multi-row headers top-down ('Group / Name')."""
        keys = []
        for column in range(columns):
            parts: list[str] = []
            for row in header_rows:
                text = row[column].text
                if text and (not parts or parts[-1] != text):
                    parts.append(text)
            keys.append(" / ".join(parts))
        return keys

    @staticmethod
    def table_items(keys: list[str] | None, rows: list[list[_Cell]]) -> str:
        """One list item per row, in row order, skipping empty cells.

        With headers: `- Key: value; Key: value`. Without: `- first: second; third`.
        A multi-line code cell becomes a fenced block inside the item, after its key.
        """
        items = []
        any_code = False
        for row in rows:
            labelled = []
            code_cells = []
            for column, cell in enumerate(row):
                key = keys[column] if keys else ""
                if cell.code:
                    code_cells.append((key, cell.code))
                elif cell.text:
                    labelled.append(f"{key}: {cell.text}" if key else cell.text)
            if keys is None and len(labelled) > 1:
                line = f"{labelled[0]}: " + "; ".join(labelled[1:])
            else:
                line = "; ".join(labelled)
            lines = [f"- {line}"] if line else []
            for key, (language, code) in code_cells:
                label = f"{key}:" if key else ""
                if not lines:
                    lines.append(f"- {label}".rstrip())
                elif label:
                    lines += ["", f"  {label}"]
                lines.append("")
                lines += [f"  {x}" if x else "" for x in _fenced(code, language).split("\n")]
            if lines:
                items.append("\n".join(lines))
                any_code = any_code or bool(code_cells)
        return ("\n\n" if any_code else "\n").join(items)

    def table_cell(self, cell: Tag) -> _Cell:
        code = None
        pre = cell.find("pre")
        if isinstance(pre, Tag) and "\n" in _code_text(pre):
            highlight = pre.find_parent("div", class_="mw-highlight")
            in_cell = isinstance(highlight, Tag) and highlight.find_parent(["td", "th"]) is cell
            code = (_highlight_language(highlight) if in_cell else "", _code_text(pre))
        text = _clean(self.inline_children(cell))
        text = re.sub(r"^:\s*", "", re.sub(r"\s+:", ":", text))  # list-only cell: no lead ':'
        return _Cell(text, header=cell.name == "th", code=code)

    def table_grid(self, rows: list[Tag]) -> list[list[_Cell]]:
        """Cells row by row, with rowspan and colspan cells repeated."""
        grid: list[list[_Cell]] = []
        carried: dict[int, tuple[int, _Cell]] = {}  # column -> (rows left, cell)
        for tr in rows:
            cells = iter(tr.find_all(["th", "td"], recursive=False))
            row: list[_Cell] = []
            column = 0
            while True:
                if column in carried:
                    left, value = carried.pop(column)
                    if left > 1:
                        carried[column] = (left - 1, value)
                    row.append(value)
                    column += 1
                    continue
                cell = next(cells, None)
                if cell is None:
                    if any(c > column for c in carried):
                        row.append(_Cell(""))
                        column += 1
                        continue
                    break
                value = self.table_cell(cell)
                rowspan = _span(cell, "rowspan")
                for _ in range(_span(cell, "colspan")):
                    row.append(value)
                    if rowspan > 1:
                        carried[column] = (rowspan - 1, value)
                    column += 1
            if row:
                grid.append(row)
        return grid


# ------------------------------------------------------------------------ validation

_FENCED_CODE = re.compile(r"^[ ]*(`{3,}|~{3,}).*?^[ ]*\1[ \t]*$", re.M | re.S)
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
            for label, tables in (
                ("dropped table", result.dropped_tables),
                ("table as list", result.listed_tables),
            ):
                for table in tables:
                    print(
                        f"  {label} | {article.id} | section: {table.section} | "
                        f"caption: {table.caption or '(none)'} | "
                        f"{table.rows} rows x {table.columns} cols | {table.reason}"
                    )
            for problem in check_markdown(result.markdown):
                print(f"  PROBLEM: {problem}")
                failures += 1

        sources = render_sources(manifest).encode("utf-8")
        if not SOURCES_PATH.is_file() or SOURCES_PATH.read_bytes() != sources:
            SOURCES_PATH.write_bytes(sources)
            print(f"written   {SOURCES_PATH.relative_to(ROOT).as_posix()}")
        else:
            print(f"unchanged {SOURCES_PATH.relative_to(ROOT).as_posix()}")
    except FetchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if client is not None:
            print(f"requests sent: {client.request_count}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
