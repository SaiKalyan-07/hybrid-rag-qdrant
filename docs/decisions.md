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
