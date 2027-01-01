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
| Dense embeddings | snowflake-arctic-embed-m (768 dimensions) via FastEmbed, run locally, pinned to one commit | Free (Apache-2.0), runs on CPU, no API key. See Embedding model. |
| Sparse retrieval | Qdrant BM25 sparse vectors with the IDF modifier | Exact-term matching to complement dense search. |
| Fusion | Own Reciprocal Rank Fusion (RRF) function, constant 60, unit-tested | Simple, easy to test and to explain. |
| LLM | Gemini Flash-Lite behind a small interface | Free tier. The interface lets another model be swapped in. |
| Settings and CLI | pydantic-settings, Typer | Typed settings with clear errors; a small CLI (`hybrid-rag`) with `download-models` and `index` now, `ask` and `eval` later. |

## Free models and tools only

Everything the project runs on is free: local embeddings (FastEmbed, no API), Qdrant's sparse BM25 vectors (no paid search service), local Docker Qdrant, and the Gemini free tier for answers. No paid API is used anywhere, so anyone can clone and run the project at no cost.

## Architecture

- One small package, `hybrid_rag`, grouped by pipeline stage: indexing, retrieval, generation, evaluation.
- Only the LLM sits behind a swappable interface. Other parts stay concrete until there is a reason to change them.
- One Qdrant collection, with a dense and a sparse vector on each point.
- Point IDs are deterministic (a UUIDv5 of the chunk ID), so upserts are idempotent. `index` also deletes points of chunks that no longer exist; `index --rebuild` recreates the collection. See Indexing.
- Retrieval evaluation (recall@5, MRR) for dense, BM25 and hybrid uses no LLM.

## Tooling and supply chain

- **Dependency cooldown.** `[tool.uv] exclude-newer = "7 days"` makes uv ignore any package file uploaded in the last 7 days. This gives the community time to spot a compromised release before it reaches us. `uv.lock` stores the span (`P7D`). The cutoff moves forward when the lock is refreshed with `uv lock --upgrade`.
- **Secret scan.** gitleaks runs as a pre-commit hook. It is widely used, keeps its own rule set, and needs no baseline file.
- **Allowed lines.** Two lines carry a trailing `# gitleaks:allow` marker: the pinned tokenizer git blob hash in `src/hybrid_rag/embedding_models.py` and the test that checks it in `tests/test_tokens.py`. The value is a public 40-character SHA-1 of `tokenizer.json`, listed by the Hugging Face Hub, and the `generic-api-key` rule flagged it as a false positive. The marker exempts only those lines; there is no allowlist file and no change to the hook. A new pinned hash gets the marker only after checking that it is a public hash, never a key.
- **Pinning.** Pre-commit hooks and GitHub Actions are pinned to full commit SHAs, with the release tag in a comment. Ruff and pytest run in pre-commit through `uv run --locked`, so hooks and CI use the same locked versions.
- **Line endings.** `.gitattributes` sets `* text=auto eol=lf`, so the repository uses LF on every platform, including Windows.
- **CI.** GitHub Actions runs `ruff check`, `ruff format --check` and `pytest` on pushes to `main` and on pull requests, with read-only permissions.

## Settings and logging

- **One prefix.** Every setting is an environment variable starting with `HYBRID_RAG_` (for example `HYBRID_RAG_TOP_K`), read from the environment or a `.env` file. The prefix avoids clashes with other tools' variables such as `LOG_LEVEL`. `.env.example` lists every setting with its default.
- **Defaults are the agreed values.** Qdrant at `http://127.0.0.1:6333`, collection `wikipedia_cs`, `snowflake/snowflake-arctic-embed-m` embeddings, chunks of 350 tokens (512 at most) with 50 tokens of overlap and merging of sibling sections under 100 tokens, 20 dense and 20 BM25 candidates, RRF constant 60, top 5, and the measured BM25 average length (111.18, see Indexing). The default Gemini model name is checked against the official docs before generation is built.
- **`127.0.0.1`, not `localhost`.** The local Qdrant listens on 127.0.0.1 only. On Windows, `localhost` tries IPv6 `::1` first, and each new connection then waited about 2 seconds before falling back (measured: 2.5 s against 0.5 s).
- **Only the API keys can be missing.** Everything else has a default, so a fresh clone runs without a `.env`. The Qdrant key is optional because a local Docker Qdrant needs none. The Gemini key is optional at load time and checked only when an answer is generated, so indexing and retrieval evaluation work without it. A blank value counts as not set.
- **Clear errors.** `load_settings` turns validation failures into a `ConfigError` with one line per problem, each naming the environment variable (`HYBRID_RAG_TOP_K: Input should be greater than 0`). A `HYBRID_RAG_*` name that matches no setting is reported as a likely typo. Other keys in `.env` are ignored, so the file can be shared with other tools.
- **Secrets never printed.** Both API keys are `SecretStr`, so they show as `**********` in `repr`, `str` and JSON dumps. Error messages never include input values. The log formatter also replaces the raw key values in every line, tracebacks included, as a second layer in case a key ends up in a URL or an exception message.
- **Logging.** Standard-library `logging` on the root logger, writing to stderr, level from `HYBRID_RAG_LOG_LEVEL`. No extra logging library.
- **Tests are isolated.** A pytest fixture removes every `HYBRID_RAG_*` variable and runs each test in an empty temporary folder, so a developer's `.env` is never read and tests behave the same locally and in CI. Tests use obviously fake keys.
- **Data models.** pydantic models, frozen. For now there is only `Chunk` (see Chunking for its fields), with a stable ID built from the article and the chunk number. Other models are added in the phase that first needs them.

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

## Embedding model

- **Choice: `snowflake/snowflake-arctic-embed-m`.** A BERT-base model (about 110M parameters, 768-dimension vectors, 512-token input) trained for retrieval, licensed Apache-2.0, and in FastEmbed's list of supported models, so it runs locally on CPU with no API key. It is larger than bge-small-en-v1.5 (384 dimensions), so retrieval is expected to be better and indexing slower; both are measured, not assumed (see below).
- **One setting, one pinned model.** `HYBRID_RAG_EMBEDDING_MODEL` names the model for both indexing and queries. Everything tied to that choice lives in one place in the code (`embedding_models.py`) and cannot be set separately: the Hugging Face repository (`Snowflake/snowflake-arctic-embed-m`) and commit (`fc74610d18462d218e312aa986ec5c8a75a98152`), the vector size, the token limit, the tokenizer file and the query prefix. An unknown model name is a settings error.
- **The tokenizer belongs to the model.** Chunk sizes are counted with that model's own `tokenizer.json`, from the same repository and commit (711,649 bytes, git blob `3c0e6344ec45a9a6e5a621d6711baf109c2d9f87`), so a "350-token chunk" means 350 tokens to the model that encodes it. Only that one file is downloaded for chunking. Its size and git blob hash are checked after download, and a mismatch is an error. Truncation and padding are switched off, so an over-long chunk is counted at its real length. The file is cached under `.cache/huggingface/` (not committed).
- **Query prefix (for phase 6).** Queries, and only queries, start with `Represent this sentence for searching relevant passages: `, as the model card specifies. FastEmbed does not add it, so the retrieval code must. Documents get no prefix.
- **Loading and timing (phase 5).** FastEmbed's model entry has no revision, so the model is loaded from the pinned commit through `specific_model_path` (see Indexing). A full index of the 1,037 chunks took 446 s and 454 s on a 4-core laptop CPU (Intel i7-8665U), about 0.43 s per chunk, almost all of it dense encoding. That is under the 10-minute limit, so the model stays; phase 8 still compares it with bge-small-en-v1.5.
- **For phase 8.** The model is compared with bge-small-en-v1.5 on the tuning set. If the larger model wins by one question or less, the smaller model is used: that gap is within the noise of a 20-question set and not worth the extra size and indexing time.
- **Tests and CI never download it.** The chunker takes any token counter, and tests use a fake one (one token per word). `HF_HUB_OFFLINE=1` is set in CI and in the test fixture, so an accidental download fails instead of passing silently. A test checks that importing the chunker does not load `tokenizers` or `huggingface_hub`.
- **Dependency: `tokenizers` 0.23.3** (runtime), which brings `huggingface-hub` 2.8.0 and 10 more packages (12 new in all, approved before install, all older than the 7-day cooldown). 0.23.3 rather than 1.x because FastEmbed 0.10.0 requires `tokenizers` below 1.0; choosing it now avoids a downgrade in phase 5.

## Chunking

- **Loader.** `load_articles` reads `data/articles.toml` and each article in manifest order and converts CRLF and lone CR to LF (and drops a byte-order mark), so a Windows checkout gives the same chunks. A listed file that is missing, an article file that is not listed, or a malformed entry is an error.
- **Sections.** Articles are split at `#`, `##` and `###`. A line inside a fenced code block is never a heading, so `# run show ospf route` in a BGP console example stays code. Text before the first `##` is the lead, labelled `Introduction`. An article without headings is one section, split by paragraphs. Sections with no text of their own (a `##` followed straight by its `###` children, for example) are skipped; their titles still appear in their children's prefixes.
- **Sizes.** Target 350 tokens per chunk, hard maximum 512 (the model's limit), overlap 50, all from settings. Every size counts the titles prefix and the model's special tokens. After chunking, every chunk is counted on its full embedded text; one over 512 stops the run with an error, nothing is truncated.
- **Splitting.** A section that fits the target is one chunk. A longer one is cut at the coarsest boundary that works: blocks (paragraph, code block, table, list, quote), then table rows or list items, then sentences, then words. Sentence splitting never cuts inside inline code (where the corpus keeps its math), after common abbreviations such as "e.g.", or after initials such as "E. F. Codd".
- **Whole units up to 512.** A code block, a table row or a list item stays whole even above 350, as long as its chunk fits 512. Only above that is it split: a code block at line ends into parts that each carry the opening and closing fence, a nested list item at its sub-items with its first line repeated. A split table repeats its header row in every chunk. In the corpus, 5 chunks are above 350 (three long TLS list items, one B-tree list item, one Python code block, 351 to 466 tokens) and none is above 512.
- **Balanced splitting.** When a section needs several chunks, the chunks are filled to about equal size rather than greedily to 350, so a long section does not end in a tiny chunk.
- **Overlap.** Within one section only, each chunk after the first starts with up to 50 tokens from the end of the previous one: whole sentences, rows or items where they fit, otherwise the last words of a sentence. Code is never repeated as overlap. Sections never overlap each other.
- **Lead-ins.** A line that introduces what follows (a bold label such as `**Marker: 128 bits**`, a line ending in `:`, or a `Table: ...` caption) is not left at the end of a chunk: it moves to the next chunk with what it introduces, but only if that still fits the target. Otherwise it stays where it was. (A first version let a lead-in push a chunk up to the 512 limit; the first full run caught it: a paragraph, a caption and a table made a 387-token chunk.)
- **Prefix.** The embedded text is the titles path (`Transmission Control Protocol > Protocol operation > Data transfer`), a blank line, then the chunk text. The prefix gives each chunk its context for both dense and BM25 search.
- **Chunk fields.** Stable ID `article#0000` (article id plus the chunk's position in the article), article id, title, subject, the heading paths of the sections it covers, text, embedded text, the permanent link to the pinned revision, and its token count. The same corpus, settings and tokenizer always give the same chunks (tested).
- **Merging short sections (decided after measuring).** Sibling sections under the same `##` heading (the `##` section's own text and its `###` children) that are shorter than `HYBRID_RAG_CHUNK_MERGE_MIN_TOKENS` are merged, in order, but only while the merged chunk fits the 350 target. Merging never crosses a `##` heading or an article, and the lead is never merged. A merged chunk's prefix stops at the shared `##` title, its text keeps the `### Title` lines, and it lists every section it covers. The threshold is **100**, chosen from a full run with the real tokenizer:

  | Merge below | Chunks | Min | Median | Max | Under 50 | Under 100 | Over 512 |
  |---|---|---|---|---|---|---|---|
  | off | 1,098 | 17 | 243 | 466 | 20 | 117 | 0 |
  | 50 | 1,084 | 29 | 245 | 466 | 6 | 101 | 0 |
  | 75 | 1,063 | 29 | 247 | 466 | 6 | 74 | 0 |
  | **100** | **1,037** | **29** | **251** | **466** | **6** | **52** | **0** |
  | 125 | 1,023 | 29 | 256 | 466 | 6 | 55 | 0 |
  | 150 | 1,014 | 29 | 258 | 466 | 6 | 56 | 0 |

  At 100, chunks under 100 tokens fall by more than half and chunks under 50 from 20 to 6, while the largest chunk is unchanged (a merge must fit the target). Higher thresholds do not reduce small chunks further, and they put more sections into each chunk, which makes citations less precise. The 6 chunks still under 50 cannot be merged under these rules: one is a `##` section with no `###` children, one is a lead, and four have siblings too large to combine with them within 350 tokens. The original estimate of 600 to 1,000 chunks was revised to 1,040 to 1,170 in the corpus phase; the measured 1,037 (1,098 without merging) matches the revised estimate.

## Indexing

- **Local Qdrant.** `docker-compose.yml` runs `qdrant/qdrant:v1.21.0`, pinned to its multi-arch index digest (`sha256:2cbc4543…aeb23`, published 2026-12-21, older than the 7-day cooldown), the same minor version as qdrant-client 1.21.0. The REST port is published on `127.0.0.1:6333` only; gRPC is not published because the client uses REST. Storage is a named Docker volume (`qdrant-storage`), not a bind mount, because Qdrant's docs warn that Windows/WSL bind mounts can lose data. `QDRANT__TELEMETRY_DISABLED=true` turns off Qdrant's anonymous usage statistics (the server logs "Telemetry reporting disabled").
- **Collection.** One collection, with a named dense vector `dense` (size from the embedding model, cosine) and a named sparse vector `bm25` with the IDF modifier, so Qdrant computes BM25's IDF from the stored documents at query time. Qdrant's docs now recommend BM25 on a full-text index instead of the BM25 model; this project keeps sparse BM25 vectors (as planned), because they fit the one-collection hybrid design and the model's parameters are pinned and measured here.
- **Points.** The point ID is a UUIDv5 of the chunk ID (namespace `uuid5(NAMESPACE_URL, "hybrid-rag:chunk")`), so the same chunk always gets the same point. The payload holds every chunk field, including the readable `chunk_id`, plus `index_info`: the embedding model and revision, the BM25 model and revision, and the BM25 average length the vectors were made with.
- **What is encoded.** Each chunk's `embedded_text` (titles prefix plus text), for both vectors. Documents get no prefix; the query prefix is for queries only (phase 6).
- **`hybrid-rag index`.** Connects first, so an unreachable Qdrant fails at once with a message naming the URL and `docker compose up -d`. A server whose version is more than one minor version away from the client's is refused. It then verifies the model files, chunks the corpus, measures the BM25 average length, encodes and upserts in batches of 64 with `wait=True`, deletes points of chunks that no longer exist (see below), and checks that the point count equals the chunk count. An existing collection is reused only if its vectors match (names, size, cosine, IDF) and its points' `index_info` matches the settings; otherwise the run stops and suggests `--rebuild`. `index --rebuild` deletes and recreates the collection.
- **Stale points (accepted with conditions).** When an article shrinks or the chunking settings change, some chunk IDs disappear; without cleanup their old points would stay searchable. So `index` deletes every point whose ID is not one of the current chunks, under these conditions:
  1. Deletion is the last write, and runs only after every upsert has succeeded. A failed encode or Qdrant write raises before it.
  2. Nothing is deleted unless the corpus is complete: every article listed in `data/articles.toml` must load (a missing or unlisted file, or an empty manifest, is an error) and must produce at least one chunk, and every chunk must belong to a listed article. All these checks, and the BM25 average-length check, run before the collection is touched. Any failing step stops the run with nothing deleted.
  3. The number of deleted points is logged on every run (also when it is 0) and printed in the summary.
  4. Tests cover a shrunken article (only its removed chunks go), a missing article file, an article with no chunks, an empty corpus, a failed encode after earlier batches were written, and a failed Qdrant write; in each failure case the old points all remain.
- **Verified on local Qdrant.** Two runs in a row gave 1,037 points each (the second updated the same points, 0 stale). Full time 446 s, then 454 s, including model loading and chunking.
- **BM25 parameters.** FastEmbed's BM25 (`Qdrant/bm25`) with its defaults k = 1.2 and b = 0.75, English Snowball stemming and its English stopword list. These are code constants, pinned with the model files.
- **BM25 average length: 111.18 (measured).** BM25 divides each document's length by the corpus average, so the average must be measured the way FastEmbed counts a document: punctuation removed, tokenized, stopwords, punctuation tokens and tokens over 40 characters dropped, then stemmed. FastEmbed's public `token_count()` counts before that filtering and would give 174.12; the dense tokenizer gives 239.38; FastEmbed's default is 256. Over the 1,037 chunks the measured mean is 111.18 (min 15, median 116, max 201). It is the default of `HYBRID_RAG_BM25_AVG_LEN`. Every `index` run measures it again and stops if the setting is more than 1% off, naming the value to set, so the vectors always match the corpus.
- **The length measure uses FastEmbed internals.** FastEmbed has no public method for the length it uses, so the encoder calls the same steps as FastEmbed's document encoding (including the private `_stem`). FastEmbed is pinned below 0.11, and a test inverts the weights FastEmbed returns and checks that they imply exactly the measured length.
- **Model files, pinned and verified.** Every file is listed in `embedding_models.py` with its size and hash, at the pinned commit:

  | Repository @ commit | File | Bytes | Hash |
  |---|---|---|---|
  | `Snowflake/snowflake-arctic-embed-m` @ `fc74610d…` | `onnx/model.onnx` | 435,811,541 | SHA-256 `564e6c65…ce971` |
  | same | `tokenizer.json` | 711,649 | git blob `3c0e6344…f87` |
  | same | `tokenizer_config.json` | 1,381 | git blob `3772ddb2…beabe` |
  | same | `config.json` | 738 | git blob `7926f2c8…bc3` |
  | same | `special_tokens_map.json` | 695 | git blob `9bbecc17…bfa` |
  | `Qdrant/bm25` @ `22b8d2af…e412` | `english.txt` (stopwords) | 936 | git blob `1280aa3b…36e9` |

  Both repositories are Apache-2.0. `hybrid-rag download-models` is the only command that contacts the Hugging Face Hub. It downloads exactly these files into `.cache/huggingface/` (not committed) and verifies each one. `index` checks every file's size and hash again before loading (1.4 seconds for the ONNX file), and a missing or changed file stops it with a message to run `download-models`.
- **No network at run time.** Both FastEmbed models load from the verified local folder through `specific_model_path` with `local_files_only=True`, so FastEmbed never downloads. The dense model runs with `providers=["CPUExecutionProvider"]`, which rules out GPU auto-selection and CoreML (whose FastEmbed path can fetch a separate model copy). `index` sets `HF_HUB_OFFLINE=1`. The CLI sets `HF_HUB_DISABLE_TELEMETRY=1`: without it, huggingface_hub 2.8 fetches a list of AI-agent tools from the Hub before its first request and adds the detected tool to its User-Agent header (seen once, during the model download). qdrant-client's built-in FastEmbed inference is not used, so it only talks to the configured Qdrant URL.
- **Dense model in FastEmbed.** CLS pooling then L2 normalization, as the model card specifies. Inputs are truncated at 512 tokens (from `tokenizer_config.json`), which no chunk reaches.
- **Tests stay offline.** Pipeline and CLI tests use fake encoders, store tests use qdrant-client's in-memory mode (which supports the IDF modifier; checked before relying on it), and the BM25 tests run FastEmbed's real BM25 from a temporary folder with a five-word stopword file. No test downloads a model or needs a running Qdrant, and CI keeps `HF_HUB_OFFLINE=1`.
- **Windows note.** onnxruntime 1.32 crashed on import with an older Microsoft Visual C++ runtime (14.28). The current Visual C++ Redistributable (x64) fixes it.

## Dependencies added for indexing

- **fastembed 0.10.0** (below 0.11, because the BM25 length measure uses its internals), **qdrant-client 1.21.0** (below 1.22, to stay within one minor version of the pinned server) and **typer 0.29.5**. With their dependencies that is 28 new packages, approved before install, all older than the 7-day cooldown; no existing version changed. Among them: onnxruntime 1.32.0 (runs the ONNX model), numpy, mmh3 (BM25 token ids), py-rust-stemmers (Snowball stemming), grpcio and httpx (qdrant-client), and rich (Typer's output).
