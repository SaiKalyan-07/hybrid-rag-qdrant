"""Tests for scripts/fetch_articles.py. No network: HTML is hand-written, HTTP is faked."""

# The HTML fixtures read best unwrapped.
# ruff: noqa: E501

import gzip
import importlib.util
import io
import json
import re
import socket
import sys
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_articles.py"
_spec = importlib.util.spec_from_file_location("fetch_articles", _SCRIPT)
assert _spec is not None and _spec.loader is not None
fa = importlib.util.module_from_spec(_spec)
sys.modules["fetch_articles"] = fa
_spec.loader.exec_module(fa)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if any test tries to open a real connection."""

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("tests must not use the network")

    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


def parsoid(body: str, revision: int = 42) -> str:
    return (
        '<!DOCTYPE html>\n<html prefix="mw: http://mediawiki.org/rdf/" '
        f'about="https://en.wikipedia.org/wiki/Special:Redirect/revision/{revision}">'
        '<head><meta charset="utf-8"/><meta property="mw:htmlVersion" content="2.8.0"/>'
        "<title>Sample</title></head>"
        f'<body class="mw-parser-output">{body}</body></html>'
    )


SAMPLE = parsoid(
    """
<section data-mw-section-id="0">
  <div role="note" class="hatnote">For other uses, see Sample (disambiguation).</div>
  <table class="infobox"><tr><th>Developer</th><td>Someone</td></tr></table>
  <p><b>Sample</b> is a protocol<sup class="mw-ref reference" typeof="mw:Extension/ref"><a>[1]</a></sup>
  used   for <a href="./Testing">testing</a>.<sup class="noprint Inline-Template Template-Fact">[citation needed]</sup></p>
  <figure typeof="mw:File/Thumb"><img src="x.png" alt="diagram"/><figcaption>A caption</figcaption></figure>
</section>
<section data-mw-section-id="1"><h2 id="Design">Design</h2>
  <p>The array <code>a[1]</code> holds 2<sup>32</sup> values and log<sub>2</sub> n steps.</p>
  <p>Window: <span class="mwe-math-element"><span class="mwe-math-mathml-inline" style="display:none">
  <math alttext="{\\displaystyle {\\frac {1}{cwnd}}}"><semantics></semantics></math></span>
  <img class="mwe-math-fallback-image-inline" alt="{\\displaystyle {\\frac {1}{cwnd}}}"/></span> per ACK.</p>
  <section data-mw-section-id="2"><h3 id="Header">Header</h3>
    <ul><li>Source port<ul><li>16 bits</li></ul></li><li>Length</li></ul>
    <ol><li>First</li><li>Second</li></ol>
    <h4 id="Checksum">Checksum</h4>
    <p>Optional in IPv4.</p>
    <div class="mw-highlight mw-highlight-lang-c mw-content-ltr"><pre>int a[2] = {0, 1};
if (x) {

    return a[1];
}
</pre></div>
  </section>
  <table class="wikitable"><caption>Header fields</caption>
    <tr><th>Offset</th><th>Field</th></tr>
    <tr><td rowspan="2">0</td><td>Source | port</td></tr>
    <tr><td>Destination port</td></tr>
  </table>
  <table class="wikitable"><caption>Big table</caption>
    <tr><th>1</th><th>2</th><th>3</th><th>4</th><th>5</th><th>6</th><th>7</th></tr>
    <tr><td>a</td><td>b</td><td>c</td><td>d</td><td>e</td><td>f</td><td>g</td></tr>
  </table>
  <table><tr><td>layout</td></tr></table>
  <div role="navigation" class="navbox">Networking protocols navbox</div>
</section>
<section data-mw-section-id="3"><h2 id="See_also">See also</h2><ul><li>Other protocol</li></ul></section>
<section data-mw-section-id="4"><h2 id="References">References</h2>
  <div class="mw-references-wrap" typeof="mw:Extension/references"><ol class="references"><li>Ref one</li></ol></div>
</section>
<section data-mw-section-id="5"><h2 id="External_links">External links</h2><ul><li>Site</li></ul></section>
"""
)

EXPECTED = """\
# Sample

Sample is a protocol used for testing.

## Design

The array `a[1]` holds 2^32 values and log_2 n steps.

Window: `{\\frac {1}{cwnd}}` per ACK.

### Header

- Source port
  - 16 bits
- Length

1. First
2. Second

**Checksum**

Optional in IPv4.

```c
int a[2] = {0, 1};
if (x) {

    return a[1];
}
```

Table: Header fields

| Offset | Field |
|---|---|
| 0 | Source \\| port |
| 0 | Destination port |

Table: Big table

- 1: a; 2: b; 3: c; 4: d; 5: e; 6: f; 7: g
"""


# ------------------------------------------------------------------------- converter


def test_converts_sample_to_expected_markdown() -> None:
    assert fa.convert(SAMPLE, "Sample").markdown == EXPECTED


def test_conversion_is_byte_identical_on_repeat() -> None:
    assert fa.convert(SAMPLE, "Sample").markdown == fa.convert(SAMPLE, "Sample").markdown


def test_output_passes_its_own_checks() -> None:
    assert fa.check_markdown(fa.convert(SAMPLE, "Sample").markdown) == []


def test_tables_are_reported_with_section_caption_and_size() -> None:
    result = fa.convert(SAMPLE, "Sample")
    assert result.dropped_tables == [
        fa.TableReport("Design", "", 1, 1, "layout table without a header row"),
    ]
    assert result.listed_tables == [
        fa.TableReport("Design", "Big table", 2, 7, "more than 6 columns"),
    ]


def test_long_table_becomes_one_item_per_row_in_order() -> None:
    body = "".join(f"<tr><td>{i}</td><td>v{i}</td></tr>" for i in range(22))
    html = parsoid(
        f'<h2>Data</h2><table class="wikitable"><tr><th>Code</th><th>Name</th></tr>{body}</table>'
    )
    result = fa.convert(html, "T")
    assert "|" not in result.markdown
    assert "- Code: 0; Name: v0\n- Code: 1; Name: v1\n" in result.markdown
    assert result.markdown.index("Code: 9;") < result.markdown.index("Code: 10;")
    assert result.listed_tables[0].reason == "more than 20 body rows"
    assert result.listed_tables[0].section == "Data"


def test_long_cell_without_header_row_uses_first_cell_as_label() -> None:
    """Like NAT types: two columns, no header row, one long description."""
    long_text = "Once mapped, any packets are sent through the same port. " * 6
    html = parsoid(
        '<h2>Types</h2><table class="wikitable"><caption>NAT types</caption>'
        f"<tr><td>Full cone NAT</td><td>{long_text}</td></tr>"
        "<tr><td>Restricted cone NAT</td><td>Short text.</td></tr></table>"
    )
    result = fa.convert(html, "T")
    assert (
        f"Table: NAT types\n\n- Full cone NAT: {long_text.strip()}\n"
        "- Restricted cone NAT: Short text.\n"
    ) in result.markdown
    assert result.listed_tables[0].reason == "a cell over 300 characters"


def test_multi_row_headers_become_one_key_per_column_and_empty_cells_are_skipped() -> None:
    html = parsoid(
        '<h2>Ciphers</h2><table class="wikitable">'
        '<tr><th rowspan="2">Cipher</th><th colspan="6">Protocol version</th><th rowspan="2">Status</th></tr>'
        "<tr><th>SSL 2.0</th><th>SSL 3.0</th><th>TLS 1.0</th><th>TLS 1.1</th><th>TLS 1.2</th><th>TLS 1.3</th></tr>"
        '<tr><th>AES GCM</th><td></td><td></td><td></td><td></td><td>Secure</td><td>Secure</td><td rowspan="2">Defined</td></tr>'
        "<tr><th>RC4</th><td>Insecure</td><td>Insecure</td><td>Insecure</td><td>Insecure</td><td>Insecure</td><td>n/a</td></tr>"
        "</table>"
    )
    markdown = fa.convert(html, "T").markdown
    assert (
        "- Cipher: AES GCM; Protocol version / TLS 1.2: Secure; "
        "Protocol version / TLS 1.3: Secure; Status: Defined\n"
        "- Cipher: RC4; Protocol version / SSL 2.0: Insecure; Protocol version / SSL 3.0: Insecure; "
        "Protocol version / TLS 1.0: Insecure; Protocol version / TLS 1.1: Insecure; "
        "Protocol version / TLS 1.2: Insecure; Protocol version / TLS 1.3: n/a; Status: Defined\n"
    ) in markdown


def test_non_wikitable_with_header_row_keeps_code_and_timeline() -> None:
    """Like the isolation examples: each statement stays tied to its transaction, in order."""
    sql = '<div class="mw-highlight mw-highlight-lang-sql"><pre>BEGIN;\nSELECT age FROM users;\n</pre></div>'
    html = parsoid(
        "<h2>Dirty reads</h2><table><tr><th>Transaction 1</th><th>Transaction 2</th></tr>"
        f"<tr><td>{sql}</td><td></td></tr>"
        f"<tr><td></td><td>{sql.replace('SELECT age FROM users', 'UPDATE users SET age = 21')}</td></tr>"
        "</table>"
    )
    result = fa.convert(html, "T")
    assert (
        "- Transaction 1:\n\n  ```sql\n  BEGIN;\n  SELECT age FROM users;\n  ```\n\n"
        "- Transaction 2:\n\n  ```sql\n  BEGIN;\n  UPDATE users SET age = 21;\n  ```\n"
    ) in result.markdown
    assert result.listed_tables[0].reason == "multi-line code in a cell"
    assert fa.check_markdown(result.markdown) == []


def test_list_inside_a_cell_follows_its_label_after_a_colon() -> None:
    """Like NAT types: the name and a bulleted list share one cell; the other cell is an image."""
    html = parsoid(
        '<h2>S</h2><table class="wikitable"><caption>NAT types</caption>'
        "<tr><td><b>Full Cone NAT</b>, or NAT 1<ul><li>Mapped once.</li><li>Any host can send</li>"
        "<li>last</li></ul></td>"
        '<td><figure typeof="mw:File"><img/></figure></td></tr>'
        "<tr><td><ul><li>Only a list</li></ul></td><td></td></tr></table>"
    )
    markdown = fa.convert(html, "T").markdown
    assert "| Full Cone NAT, or NAT 1: Mapped once. Any host can send; last |  |" in markdown
    assert "| Only a list |  |" in markdown


def test_math_and_inline_code_in_cells_are_kept() -> None:
    math = (
        '<math class="mwe-math-element" data-mw=\'{"name":"math","attrs":{},'
        '"body":{"extsrc":"O(\\\\log n)"}}\'><mi>O</mi></math>'
    )
    html = parsoid(
        '<h2>S</h2><table class="wikitable"><tr><th>Operation</th><th>Cost</th></tr>'
        f"<tr><td><code>find(k)</code></td><td>{math}</td></tr></table>"
    )
    assert "| `find(k)` | `O(\\log n)` |" in fa.convert(html, "T").markdown


def test_layout_wrapper_table_is_unwrapped_and_inner_tables_converted() -> None:
    inner = (
        '<table class="wikitable"><caption>{name}</caption>'
        "<tr><th>ID</th><th>Title</th></tr><tr><td>1</td><td>{title}</td></tr></table>"
    )
    html = parsoid(
        "<h2>5NF</h2><table><tr>"
        f"<td>{inner.format(name='Franchisee - Book', title='Learning SQL')}</td>"
        f"<td>{inner.format(name='Store - Book', title='SQL Basics')}</td>"
        "</tr></table>"
    )
    result = fa.convert(html, "T")
    assert (
        "Table: Franchisee - Book\n\n| ID | Title |\n|---|---|\n| 1 | Learning SQL |\n\n"
        "Table: Store - Book\n\n| ID | Title |\n|---|---|\n| 1 | SQL Basics |\n"
    ) in result.markdown
    assert result.dropped_tables == [] and result.listed_tables == []


@pytest.mark.parametrize(
    ("columns", "caption", "reason"),
    [(34, "UDP header format", "bit layout"), (3, "Leaf node structure", "layout diagram")],
)
def test_bit_layouts_and_layout_diagrams_are_dropped(
    columns: int, caption: str, reason: str
) -> None:
    cells = "".join(f"<th>{i}</th>" for i in range(columns))
    html = parsoid(
        f'<h2>S</h2><table class="wikitable"><caption>{caption}</caption><tr>{cells}</tr>'
        f"<tr>{cells.replace('th>', 'td>')}</tr></table>"
    )
    result = fa.convert(html, "T")
    assert result.dropped_tables == [fa.TableReport("S", caption, 2, columns, reason)]
    assert caption not in result.markdown


def test_colspan_is_repeated_and_short_rows_are_padded() -> None:
    html = parsoid(
        '<h2>S</h2><table class="wikitable"><tr><th colspan="2">Both</th><th>C</th></tr>'
        "<tr><td>1</td></tr></table>"
    )
    assert "| Both | Both | C |\n|---|---|---|\n| 1 |  |  |" in fa.convert(html, "T").markdown


def test_table_nested_in_a_data_table_cell_is_flattened_into_the_cell() -> None:
    html = parsoid(
        '<h2>S</h2><table class="wikitable"><tr><th>Book</th><th>Subjects</th></tr>'
        "<tr><td>Beginning MySQL</td><td><table><tr><td>MySQL</td></tr><tr><td>Database</td></tr>"
        "</table></td></tr></table>"
    )
    assert "| Beginning MySQL | MySQL, Database |" in fa.convert(html, "T").markdown


def test_bold_footnote_label_left_under_a_table_is_dropped() -> None:
    """Like TLS: `<p><b>Notes</b></p>` after a table whose footnotes were removed."""
    html = parsoid(
        '<h2>Cipher</h2><table class="wikitable"><tr><th>A</th></tr><tr><td>x</td></tr></table>'
        "<p><b>Notes</b></p><dl><dt>References</dt></dl>"
        "<p>Read the <b>Notes</b> below.</p><p><b>Notes</b> on usage follow.</p>"
        "<p><b>Data integrity</b></p>"
    )
    markdown = fa.convert(html, "T").markdown
    assert "\n\nNotes\n" not in markdown and "**References**" not in markdown
    assert "Read the Notes below." in markdown  # running text is untouched
    assert "Notes on usage follow." in markdown
    assert "\n\nData integrity\n" in markdown  # other bold labels are kept


def test_dropped_section_without_section_wrapper_stops_at_next_heading() -> None:
    html = parsoid(
        "<h2>Intro</h2><p>Keep.</p><h2>See also</h2><p>Drop.</p><h3>Sub</h3><p>Drop too.</p>"
        "<h2>Later</h2><p>Keep later.</p>"
    )
    markdown = fa.convert(html, "T").markdown
    assert "Drop" not in markdown
    assert "Keep later." in markdown


def test_block_math_becomes_its_own_paragraph() -> None:
    html = parsoid(
        '<h2>S</h2><p>Text</p><span class="mwe-math-element mwe-math-element-block">'
        '<math alttext="{\\displaystyle x^{2}}"></math></span><p>After</p>'
    )
    assert "Text\n\n`x^{2}`\n\nAfter" in fa.convert(html, "T").markdown


PARSOID_MATH = (
    '<math class="mwe-math-element mwe-math-element-inline" typeof="mw:Extension/math" '
    'data-mw=\'{"name":"math","attrs":{ATTRS},"body":{"extsrc":"O(\\\\log n)"}}\'>'
    "<mrow><mi>O</mi><mo>(</mo><mi>log</mi><mi>n</mi><mo>)</mo></mrow></math>"
)


def test_native_parsoid_math_uses_the_data_mw_source() -> None:
    """Current Parsoid output: a bare <math> with the LaTeX only in data-mw."""
    html = parsoid(f"<h2>S</h2><p>Search takes {PARSOID_MATH.replace('ATTRS', '')} time.</p>")
    assert "Search takes `O(\\log n)` time." in fa.convert(html, "T").markdown


def test_native_parsoid_block_math_is_its_own_paragraph() -> None:
    math = PARSOID_MATH.replace("ATTRS", '"display":"block"')
    html = parsoid(f"<h2>S</h2><p>Before</p><div>{math}</div><p>After</p>")
    assert "Before\n\n`O(\\log n)`\n\nAfter" in fa.convert(html, "T").markdown


def test_math_without_any_source_keeps_its_visible_text() -> None:
    html = parsoid('<h2>S</h2><p>Cost <math class="mwe-math-element"><mi>n</mi></math>.</p>')
    assert "Cost `n`." in fa.convert(html, "T").markdown


def test_soft_hyphens_are_removed() -> None:
    html = parsoid("<h2>S</h2><p>Sig\u00adnal\u00ading</p>")
    assert "Signaling" in fa.convert(html, "T").markdown


def test_paragraph_that_looks_like_markdown_syntax_is_escaped() -> None:
    html = parsoid("<h2>S</h2><p># not a heading</p><p>1. not a list</p><p>- nor this</p>")
    markdown = fa.convert(html, "T").markdown
    assert "\\# not a heading" in markdown
    assert "1\\. not a list" in markdown
    assert "\\- nor this" in markdown


def test_code_containing_backticks_gets_a_longer_fence() -> None:
    html = parsoid("<h2>S</h2><pre>```\nx\n```</pre>")
    assert "````\n```\nx\n```\n````" in fa.convert(html, "T").markdown


def test_check_markdown_flags_reference_markers_outside_code_only() -> None:
    good = "# T\n\n## S\n\nCode `a[1]` here.\n\n```\nb[2]\n```\n"
    assert fa.check_markdown(good) == []
    bad = "# T\n\n## S\n\nClaim.[3]\n"
    assert fa.check_markdown(bad) == ["has [n] markers outside code: [3]"]


def test_check_markdown_flags_format_problems() -> None:
    problems = fa.check_markdown("No title  \r\n\n")
    assert "does not start with a '# ' title" in problems
    assert "has no '## ' heading" in problems
    assert "contains CR characters" in problems
    assert "has trailing whitespace" in problems
    assert "does not end with exactly one newline" in problems


# ------------------------------------------------------------------- parsoid check


def test_check_parsoid_accepts_matching_revision() -> None:
    assert fa.check_parsoid(parsoid("<p>x</p>", revision=7), 7) == "2.8.0"


def test_check_parsoid_rejects_plain_html_and_other_revisions() -> None:
    with pytest.raises(fa.FetchError, match="not Parsoid HTML"):
        fa.check_parsoid("<html><body><p>x</p></body></html>", 7)
    with pytest.raises(fa.FetchError, match="HTML is for"):
        fa.check_parsoid(parsoid("<p>x</p>", revision=8), 7)


def test_revision_html_uses_the_cache_and_offline_mode_never_fetches(tmp_path: Path) -> None:
    (tmp_path / "7.html").write_bytes(parsoid("<p>x</p>", revision=7).encode("utf-8"))
    html, fetched = fa.revision_html(None, 7, tmp_path)
    assert fetched is False and "mw:htmlVersion" in html
    with pytest.raises(fa.FetchError, match="--offline"):
        fa.revision_html(None, 8, tmp_path)


# ------------------------------------------------------------------------- network


def test_user_agent_names_project_and_repo_without_email() -> None:
    agent = fa.user_agent()
    assert agent.startswith("hybrid-rag-qdrant/")
    assert "(https://github.com/SaiKalyan-07/hybrid-rag-qdrant)" in agent
    assert f"Python-urllib/{sys.version_info.major}.{sys.version_info.minor}" in agent
    assert "@" not in agent


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/w/api.php",
        "http://en.wikipedia.org/w/api.php",
        "https://de.wikipedia.org/w/api.php",
        "https://en.wikipedia.org.evil.example/w/api.php",
        "https://en.wikipedia.org:8443/w/api.php",
    ],
)
def test_check_url_refuses_anything_but_https_en_wikipedia(url: str) -> None:
    with pytest.raises(fa.FetchError, match="refusing"):
        fa.check_url(url)


def _redirect(newurl: str) -> urllib.request.Request | None:
    handler = fa.SameHostRedirectHandler()
    request = urllib.request.Request("https://en.wikipedia.org/w/rest.php/v1/revision/1/html")
    return handler.redirect_request(request, io.BytesIO(), 302, "Found", Message(), newurl)


def test_redirect_off_en_wikipedia_is_refused() -> None:
    with pytest.raises(fa.FetchError, match="refusing"):
        _redirect("https://evil.example/page")
    with pytest.raises(fa.FetchError, match="refusing"):
        _redirect("http://en.wikipedia.org/w/rest.php/v1/revision/1/html")


def test_redirect_within_en_wikipedia_is_followed() -> None:
    followed = _redirect("/w/rest.php/v1/revision/2/html")
    assert followed is not None
    assert followed.full_url == "https://en.wikipedia.org/w/rest.php/v1/revision/2/html"


def test_opener_refuses_redirect_end_to_end() -> None:
    """urllib's redirect machinery with a fake HTTPS handler; no real handler, no network."""
    opened: list[str] = []

    class FakeHTTPS(urllib.request.BaseHandler):
        def https_open(self, request: urllib.request.Request):  # type: ignore[no-untyped-def]
            opened.append(request.full_url)
            headers = Message()
            headers["Location"] = "https://evil.example/stolen"
            response = urllib.response.addinfourl(io.BytesIO(b""), headers, request.full_url, 302)
            response.msg = "Found"
            return response

    opener = urllib.request.OpenerDirector()
    for handler in (FakeHTTPS(), fa.SameHostRedirectHandler(), urllib.request.HTTPErrorProcessor()):
        opener.add_handler(handler)
    client = fa.Client(opener=opener, sleep=lambda s: None)
    with pytest.raises(fa.FetchError, match=re.escape("contact 'https://evil.example/stolen'")):
        client.get("https://en.wikipedia.org/w/api.php")
    assert opened == ["https://en.wikipedia.org/w/api.php"]  # the redirect was never followed


class FakeResponse:
    def __init__(self, body: bytes, url: str, headers: dict[str, str] | None = None) -> None:
        self._body = body
        self._url = url
        self.headers = Message()
        for key, value in (headers or {}).items():
            self.headers[key] = value

    def read(self) -> bytes:
        return self._body

    def geturl(self) -> str:
        return self._url

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class FakeOpener:
    """Returns queued outcomes in order and records each request."""

    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = outcomes
        self.requests: list[urllib.request.Request] = []

    def open(self, request: urllib.request.Request, timeout: float) -> FakeResponse:
        assert timeout == fa.TIMEOUT_SECONDS
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, FakeResponse)
        return outcome


def http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError("https://en.wikipedia.org/x", code, "err", headers, None)


URL = "https://en.wikipedia.org/w/rest.php/v1/revision/1/html"


def test_client_honours_retry_after_then_succeeds() -> None:
    opener = FakeOpener([http_error(429, "7"), http_error(503), FakeResponse(b"ok", URL)])
    sleeps: list[float] = []
    client = fa.Client(opener=opener, sleep=sleeps.append, clock=lambda: 1000.0, log=print)
    assert client.get(URL).body == b"ok"
    # Retry-After 7s, then the 5s default backoff; the pause is covered by the waits.
    assert [s for s in sleeps if s >= 5] == [7.0, 10.0]
    assert client.request_count == 3
    sent = opener.requests[0]
    assert sent.get_header("User-agent") == fa.user_agent()
    assert sent.get_header("Accept-encoding") == "gzip"


def test_client_gives_up_after_max_attempts() -> None:
    opener = FakeOpener([http_error(503) for _ in range(fa.MAX_ATTEMPTS)])
    client = fa.Client(opener=opener, sleep=lambda s: None, log=lambda m: None)
    with pytest.raises(fa.FetchError, match="HTTP 503"):
        client.get(URL)
    assert client.request_count == fa.MAX_ATTEMPTS


def test_client_does_not_retry_other_errors_or_very_long_waits() -> None:
    client = fa.Client(opener=FakeOpener([http_error(404)]), sleep=lambda s: None)
    with pytest.raises(fa.FetchError, match="HTTP 404"):
        client.get(URL)
    client = fa.Client(opener=FakeOpener([http_error(429, "3600")]), sleep=lambda s: None)
    with pytest.raises(fa.FetchError, match="asked to wait 3600s"):
        client.get(URL)


def test_client_pauses_between_requests_and_decodes_gzip() -> None:
    body = gzip.compress(b"hello")
    opener = FakeOpener([FakeResponse(body, URL, {"Content-Encoding": "gzip"})] * 2)
    sleeps: list[float] = []
    now = iter([0.0, 0.25, 0.25])  # first request; second request's check and stamp
    client = fa.Client(opener=opener, sleep=sleeps.append, clock=lambda: next(now))
    assert client.get(URL).body == b"hello"
    client.get(URL)
    assert sleeps == [pytest.approx(fa.PAUSE_SECONDS - 0.25)]


def test_client_refuses_offsite_url_before_sending() -> None:
    opener = FakeOpener([])
    with pytest.raises(fa.FetchError, match="refusing"):
        fa.Client(opener=opener).get("https://example.com/")
    assert opener.requests == []


def test_retry_after_accepts_seconds_and_http_dates() -> None:
    now = fa.dt.datetime(2026, 12, 29, 12, 0, 0, tzinfo=fa.dt.UTC)
    assert fa.retry_after_seconds("12") == 12.0
    assert fa.retry_after_seconds("Tue, 29 Dec 2026 12:00:30 GMT", now) == 30.0
    assert fa.retry_after_seconds("soon") is None
    assert fa.retry_after_seconds(None) is None


def api_response(pages: list[dict]) -> FakeResponse:
    return FakeResponse(json.dumps({"query": {"pages": pages}}).encode(), fa.API_URL)


def test_pin_revision_queries_the_cutoff_and_returns_the_revision() -> None:
    page = {"title": "UDP", "revisions": [{"revid": 99, "timestamp": "2026-12-04T20:29:16Z"}]}
    opener = FakeOpener([api_response([page])])
    client = fa.Client(opener=opener, sleep=lambda s: None)
    assert fa.pin_revision(client, "UDP", "2026-12-22T00:00:00Z") == (99, "2026-12-04T20:29:16Z")
    url = opener.requests[0].full_url
    assert url.startswith("https://en.wikipedia.org/w/api.php?")
    for part in ("rvstart=2026-12-22T00%3A00%3A00Z", "rvdir=older", "rvlimit=1", "maxlag=5"):
        assert part in url


@pytest.mark.parametrize(
    ("page", "message"),
    [
        ({"title": "UDP", "missing": True}, "does not exist"),
        ({"title": "Udp"}, "Wikipedia calls it"),
        ({"title": "UDP", "redirect": True, "revisions": [{}]}, "is a redirect"),
        ({"title": "UDP", "revisions": []}, "no revision at or before"),
    ],
)
def test_pin_revision_refuses_bad_pages(page: dict, message: str) -> None:
    client = fa.Client(opener=FakeOpener([api_response([page])]), sleep=lambda s: None)
    with pytest.raises(fa.FetchError, match=message):
        fa.pin_revision(client, "UDP", "2026-12-22T00:00:00Z")


def test_maxlag_error_is_retried() -> None:
    lagged = FakeResponse(
        json.dumps({"error": {"code": "maxlag", "info": "lag"}}).encode(),
        fa.API_URL,
        {"Retry-After": "2"},
    )
    opener = FakeOpener([lagged, api_response([])])
    sleeps: list[float] = []
    client = fa.Client(opener=opener, sleep=sleeps.append, clock=lambda: 0.0, log=print)
    assert client.get_json({"action": "query"}) == {"query": {"pages": []}}
    assert 2.0 in sleeps


# ------------------------------------------------------------------------- manifest

MANIFEST = """\
cutoff = "2026-12-22T00:00:00Z"

[[article]]
id = "udp"
title = "User Datagram Protocol"
subject = "networking"
revision = 99
revision_timestamp = "2026-12-04T20:29:16Z"
fetched = "2026-12-20"

[[article]]
id = "tcp"
title = "Transmission Control Protocol"
subject = "networking"
"""


def test_manifest_round_trips_and_pinning_keeps_existing_pins(tmp_path: Path) -> None:
    path = tmp_path / "articles.toml"
    path.write_text(MANIFEST, encoding="utf-8")
    manifest = fa.load_manifest(path)
    page = {
        "title": "Transmission Control Protocol",
        "revisions": [{"revid": 5, "timestamp": "2026-12-01T00:00:00Z"}],
    }
    client = fa.Client(opener=FakeOpener([api_response([page])]), sleep=lambda s: None)

    pinned = fa.pin_articles(manifest, manifest.articles, client, today="2026-12-29")

    assert [a.id for a in pinned] == ["tcp"]
    assert client.request_count == 1  # udp was already pinned: no request
    udp, tcp = manifest.articles
    assert (udp.revision, udp.fetched) == (99, "2026-12-20")
    assert (tcp.revision, tcp.revision_timestamp, tcp.fetched) == (
        5,
        "2026-12-01T00:00:00Z",
        "2026-12-29",
    )
    path.write_text(fa.dump_manifest(manifest), encoding="utf-8")
    assert fa.load_manifest(path) == manifest


def test_sources_list_pinned_articles_with_permanent_and_history_links() -> None:
    manifest = fa.Manifest(
        "2026-12-22T00:00:00Z",
        [
            fa.Article(
                "lock",
                "Lock (computer science)",
                "operating-systems",
                7,
                "2026-12-01T00:00:00Z",
                "2026-12-29",
            ),
            fa.Article("tcp", "Transmission Control Protocol", "networking"),  # not pinned
        ],
    )
    text = fa.render_sources(manifest)
    assert text.startswith("# Sources\n") and text.endswith("|\n")
    assert "CC BY-SA 4.0" in text and "The text was modified." in text
    assert (
        "| `operating-systems/lock.md` | Lock (computer science) | "
        "[7](https://en.wikipedia.org/w/index.php?title=Lock_%28computer_science%29&oldid=7) | "
        "2026-12-01 | "
        "[history](https://en.wikipedia.org/w/index.php?title=Lock_%28computer_science%29&action=history) | "
        "2026-12-29 | CC BY-SA 4.0 |"
    ) in text
    assert "Transmission Control Protocol" not in text
    # Same output format as the articles (its [123](url) links are not reference markers).
    assert all(line == line.rstrip() for line in text.split("\n"))
    assert text.endswith("|\n") and not text.endswith("\n\n") and "\r" not in text


def test_dumped_manifest_is_stable() -> None:
    manifest = fa.Manifest("2026-12-22T00:00:00Z", [fa.Article("a", 'Say "hi"', "databases")])
    text = fa.dump_manifest(manifest)
    assert 'title = "Say \\"hi\\""' in text
    assert text.endswith('subject = "databases"\n')


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ('subject = "networking"', "subject must be one of"),
        ('id = "Bad_Id"', "id must be lowercase"),
        ("revision = 1", "go together"),
        ("color = 1", "unknown keys"),
    ],
)
def test_manifest_problems_are_reported(tmp_path: Path, bad: str, message: str) -> None:
    entry = {"subject": 'subject = "biology"', "id": 'id = "Bad_Id"'}
    lines = ['id = "x"', 'title = "X"', 'subject = "networking"']
    if bad.startswith("subject"):
        lines[2] = entry["subject"]
    elif bad.startswith("id"):
        lines[0] = entry["id"]
    else:
        lines.append(bad)
    path = tmp_path / "articles.toml"
    path.write_text('cutoff = "2026-12-22T00:00:00Z"\n[[article]]\n' + "\n".join(lines) + "\n")
    with pytest.raises(ValueError, match=message):
        fa.load_manifest(path)


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    entry = '[[article]]\nid = "x"\ntitle = "X"\nsubject = "databases"\n'
    path = tmp_path / "articles.toml"
    path.write_text('cutoff = "2026-12-22T00:00:00Z"\n' + entry + entry)
    with pytest.raises(ValueError, match="duplicate id"):
        fa.load_manifest(path)
