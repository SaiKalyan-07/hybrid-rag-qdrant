# Decisions

A short log of the choices made while building this project, and why.

## Stack

| Area | Choice | Why |
|---|---|---|
| Language | Plain Python 3.11+ | Small codebase. No framework needed for one retrieval pipeline. |
| Project tooling | uv (lockfile `uv.lock`), uv_build backend, `src/` layout | One tool for Python, the environment, dependencies and builds. The `src/` layout makes tests import the installed package, not files in the working folder. |
| Lint and format | Ruff | One fast tool for both. |
| Tests | pytest | Standard and simple. |
| Vector store | Qdrant, run locally in Docker | Holds dense and sparse vectors on the same point, so hybrid search needs only one collection. Settings are a URL plus an optional API key, so a hosted Qdrant can be used later without code changes. |
| Dense embeddings | bge-small-en-v1.5 via FastEmbed, run locally | Free, small, and good enough for English text. No API key needed. |
| Sparse retrieval | Qdrant BM25 sparse vectors with the IDF modifier | Exact-term matching to complement dense search. |
| Fusion | Own Reciprocal Rank Fusion (RRF) function, constant 60, unit-tested | Simple, easy to test and to explain. |
| LLM | Gemini Flash-Lite behind a small interface | Free tier. The interface lets another model be swapped in. |
| Settings and CLI | pydantic-settings, Typer | Typed settings with clear errors; a small CLI with `index`, `ask` and `eval`. |

## Architecture

- One small package, `hybrid_rag`, grouped by pipeline stage: indexing, retrieval, generation, evaluation.
- Only the LLM sits behind a swappable interface. Other parts stay concrete until there is a reason to change them.
- One Qdrant collection, with a dense and a sparse vector on each point.
- Point IDs are deterministic (article plus chunk number), so upserts are idempotent. `index --rebuild` recreates the collection. Removing stale points automatically is out of scope.
- Retrieval evaluation (recall@5, MRR) for dense, BM25 and hybrid uses no LLM.

## Tooling and supply chain

- **Dependency cooldown.** `[tool.uv] exclude-newer = "7 days"` makes uv ignore any package file uploaded in the last 7 days. This gives the community time to spot a compromised release before it reaches us. `uv.lock` stores the span (`P7D`). The cutoff moves forward when the lock is refreshed with `uv lock --upgrade`.
- **Secret scan.** gitleaks runs as a pre-commit hook. It is widely used, keeps its own rule set, and needs no baseline file.
- **Pinning.** Pre-commit hooks and GitHub Actions are pinned to full commit SHAs, with the release tag in a comment. Ruff and pytest run in pre-commit through `uv run --locked`, so hooks and CI use the same locked versions.
- **Line endings.** `.gitattributes` sets `* text=auto eol=lf`, so the repository uses LF on every platform, including Windows.
- **CI.** GitHub Actions runs `ruff check`, `ruff format --check` and `pytest` on pushes to `main` and on pull requests, with read-only permissions.

## Settings and logging

- **One prefix.** Every setting is an environment variable starting with `HYBRID_RAG_` (for example `HYBRID_RAG_TOP_K`), read from the environment or a `.env` file. The prefix avoids clashes with other tools' variables such as `LOG_LEVEL`. `.env.example` lists every setting with its default.
- **Defaults are the agreed values.** Qdrant at `http://localhost:6333`, collection `wikipedia_cs`, `BAAI/bge-small-en-v1.5` embeddings, chunks of 350 tokens with 50 tokens of overlap, 20 dense and 20 BM25 candidates, RRF constant 60, top 5. The BM25 average length stays unset until indexing measures it. The default Gemini model name is checked against the official docs before generation is built.
- **Only the API keys can be missing.** Everything else has a default, so a fresh clone runs without a `.env`. The Qdrant key is optional because a local Docker Qdrant needs none. The Gemini key is optional at load time and checked only when an answer is generated, so indexing and retrieval evaluation work without it. A blank value counts as not set.
- **Clear errors.** `load_settings` turns validation failures into a `ConfigError` with one line per problem, each naming the environment variable (`HYBRID_RAG_TOP_K: Input should be greater than 0`). A `HYBRID_RAG_*` name that matches no setting is reported as a likely typo. Other keys in `.env` are ignored, so the file can be shared with other tools.
- **Secrets never printed.** Both API keys are `SecretStr`, so they show as `**********` in `repr`, `str` and JSON dumps. Error messages never include input values. The log formatter also replaces the raw key values in every line, tracebacks included, as a second layer in case a key ends up in a URL or an exception message.
- **Logging.** Standard-library `logging` on the root logger, writing to stderr, level from `HYBRID_RAG_LOG_LEVEL`. No extra logging library.
- **Tests are isolated.** A pytest fixture removes every `HYBRID_RAG_*` variable and runs each test in an empty temporary folder, so a developer's `.env` is never read and tests behave the same locally and in CI. Tests use obviously fake keys.
- **Data models.** pydantic models, frozen. For now there is only `Chunk` (article, section, chunk number, text), with a stable ID built from the article and the chunk number. Other models are added in the phase that first needs them.

## Corpus

- **Source of truth.** The committed Markdown under `data/articles/` is the corpus. Re-fetching a pinned revision later may give different HTML, because Wikipedia's renderer and templates change over time even when the wikitext does not. So the fetch script is how the corpus was made, not a promise to rebuild it byte for byte.
- **Articles and titles.** 40 articles, listed in `data/articles.toml` with a short id, the exact English Wikipedia title and a subject (`networking`, `operating-systems`, `databases`). Short names such as Thread, Lock, Cache, Deadlock or Isolation are disambiguation pages or redirect elsewhere, so the manifest uses full titles such as `Lock (computer science)`. The script refuses a title that is missing, normalised to something else, or a redirect.
- **Pinning.** Each article is pinned to the revision that was current at a fixed cutoff (`2026-12-22T00:00:00Z`), not to the newest edit. Fresh edits are where vandalism has not been reverted yet, the same reasoning as the dependency cooldown. The manifest stores the revision ID, its timestamp and the date it was pinned. Only `--pin` writes the manifest, and only for articles that have no pin yet; existing pins and their dates never change.
- **Fetching.** Parsoid HTML for each revision from MediaWiki core's REST API (`/w/rest.php/v1/revision/{id}/html`). The older RESTBase API (`/api/rest_v1/`) is being retired. The script checks that each response is Parsoid HTML for the requested revision before caching it.
- **Polite client.** Only `https://en.wikipedia.org`, only the two request patterns above, and only for articles in the manifest. A redirect that leaves the site is refused. One request at a time with a 1-second pause, a 30-second timeout, gzip, and `maxlag=5` on Action API calls. On 429 or 503 it waits as long as `Retry-After` says (up to 5 minutes), otherwise 5, 10, 20, then 40 seconds, and gives up after 5 attempts. The User-Agent names the project, its version and the repository URL, with no email, as the Wikimedia User-Agent policy allows.
- **Cache.** Raw HTML is cached under `.cache/wikipedia/` (not committed), so a rerun sends no requests. `--offline` makes that a hard rule.
- **Conversion.** beautifulsoup4 with the standard-library HTML parser, plus our own small Markdown writer, so the output is fully under our control and the same HTML always gives the same bytes. The output is UTF-8 with LF line endings, has no trailing whitespace, and ends with exactly one newline.
  - Kept: the title as `#`, h2 as `##`, h3 as `###`, paragraphs, nested lists, code blocks (with the language when known), inline code and data tables with their captions (see Tables). h4 and lower become a bold line followed by a blank line, because the chunker works with three heading levels. Links become plain text. Superscript and subscript become `^x` and `_x`, so `2^32` stays readable. Bold and italic are dropped as noise.
  - Math: the LaTeX source as inline code, without the `\displaystyle` wrapper. Current Parsoid output is a bare MathML `<math>` element whose LaTeX is only in its `data-mw` JSON (`body.extsrc`), so that is read first, then `alttext`, then the fallback image's `alt`, and last the visible MathML text. A formula is never dropped silently. (A first version read only `alttext` and lost all 68 formulas; a regression test covers the real markup.)
  - Invisible soft hyphens (U+00AD) are removed, so words are not split for search.
  - A paragraph (or definition term) whose whole content is a bold label naming a dropped section, such as `<p><b>Notes</b></p>` under a table, is removed: the footnotes it introduced are gone, so the label alone is noise. Running text and other bold labels are untouched. A corpus scan for other one- or two-word paragraphs found only real content (lead-ins such as "For example:", and short field descriptions such as "All zeroes.").
  - Dropped: references and `[n]` markers, `[citation needed]`-style tags, infoboxes, sidebars, navboxes, hatnotes, maintenance banners, images, figures and captions, and the sections See also, Notes, References, Citations, Sources, Footnotes, Further reading, Bibliography and External links (with a few common variants). Removed elements are found by their Parsoid markup, never by editing text, so brackets inside code are kept.
- **Tables (decided after the first full run).** The first rule dropped every table that was not short, which lost 34 tables of facts (HTTP method properties, TLS algorithm support, BGP error codes, the normal-form comparison, the read-phenomena examples and more). Facts are kept now; only drawings are dropped.
  - **Dropped:** bit-layout diagrams (32 or more columns, one per bit), whose fields the article text describes; three layout-only diagrams, listed by caption in the script (the B-tree node layouts); and tables that are not `wikitable` and have no header row (pure layout).
  - **Layout wrappers:** a table that is not a `wikitable` but holds other tables (for example side-by-side tables in the normalization example) is unwrapped, and each table inside is converted on its own. A table nested inside a data table cell is flattened into that cell, its values separated by commas.
  - **Data tables:** a `wikitable`, or any table with a header row. Cells spanning several rows or columns are repeated in each position they cover. Rows whose cells are all headers form the header; several header rows are combined into one key per column, top-down (`Protocol version / TLS 1.3`).
  - **Short data tables** (at most 6 columns, at most 20 body rows, every cell under 300 characters, no multi-line code) become Markdown tables.
  - **Other data tables** become a list with one item per row, in row order, so row order (such as the timeline of the read-phenomena examples) survives: `- Method: GET; Safe: Yes; Idempotent: Yes`. Empty cells are skipped. Without a header row, the first cell is the label: `- Full Cone NAT: Once an internal address ...`. A multi-line code cell becomes a fenced block inside the item, after its key (`- Transaction 1:` then the SQL).
  - Inside a cell, math and code are kept (as inline code), and a bulleted list becomes `: first; second`, so a label and its list stay readable.
  - Captions are kept as a `Table: ...` line before the table or list.
  - Every dropped or listed table is printed with its article, section, caption, size and reason. With this rule, 44 tables are dropped (41 bit layouts and 3 B-tree node layouts) and 23 are converted to lists.
- **Ruff skips `data/`.** Ruff also formats Python code blocks inside Markdown, which would rewrite code quoted from the pinned revisions. The corpus must stay byte-for-byte what the fetch script produced, so `data/` is in Ruff's `extend-exclude`.
- **Checks on every run.** Each article must start with a `#` title, have at least one `##` heading, have no `[n]` marker outside code, and meet the output format above. A problem makes the run fail.
- **Licence and attribution.** The article text is CC BY-SA 4.0; the repository's MIT licence covers the code only. The fetch script writes `data/SOURCES.md` from the manifest on every run. For each article it lists the title, the permanent revision link, the revision date, the history page (which lists the authors), the fetch date and the licence, and it states that the text was modified and how. `data/LICENSE` says the licence applies to the article text only and links to the official legal code; it does not copy the legal code.

## Dependencies added for the corpus

- **beautifulsoup4 and soupsieve, dev group only.** They are needed only to build the corpus, not at runtime. soupsieve is held below 3 with `constraint-dependencies`, so the lock keeps the reviewed 2.x release.
