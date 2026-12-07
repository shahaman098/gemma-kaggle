# Localize

Deterministic, offline code localization for coding agents.

Given an issue text and a Python repository, Localize ranks the files, functions and
classes most likely to contain the fix. It uses BM25 over Python AST spans. There is no
index to build, no model to download, no network call, and nothing is written to disk.

```text
Likely files (BM25 over 412 non-test files):
  http/client.py
  http/retry.py
Likely functions/classes (of 3918):
  http/retry.py:88  RetryPolicy.is_retryable
  http/client.py:214  Client.send
```

## Why

Coding agents spend a large share of their tool budget navigating a repository before the
first edit. Embedding search needs an index, a model, and often a service; grep returns
too much; ctags misses call context. Localize is a zero-infrastructure first pass that
works inside an offline sandbox.

On 125 real issue-to-file tasks (fastapi, rich, requests), the shipped ranker puts a
gold file in the top 5 **81.6%** of the time and at rank 1 **50.4%** of the time.
Method, caveats, and raw results: [`docs/benchmark-issues.md`](docs/benchmark-issues.md).

## Install

```bash
pip install -e .
# or build a wheel
python -m pip wheel --no-deps -w dist .
```

Python 3.9+. Standard library only.

## Use

### Rank files and symbols

```bash
localize rank --root /path/to/repo "KeyError when retrying a request with no Retry-After"
localize rank --root /path/to/repo --json --top 10 "..."   # machine-readable
```

### Build a context pack

`context` emits a bounded, line-numbered Markdown pack with the best-ranked symbols.
This is the form most useful to an agent: it can paste the pack into a prompt instead of
reading whole files.

```bash
localize context --root /path/to/repo --top-files 3 "KeyError when retrying a request"
localize context --root /path/to/repo --max-chars 8000 --out context.md "..."
```

### Python API

```python
from localize import build_index, rank, format_text, build_context

result = rank("/path/to/repo", "KeyError when retrying a request")
print(format_text(result))
print(result.symbols[0].path, result.symbols[0].line, result.symbols[0].name)

# Reuse the parse for several questions about the same checkout.
index = build_index("/path/to/repo")
first = index.query("retry after header", top_files=5)
second = index.query("connection pool timeout", top_files=5)

print(build_context("/path/to/repo", "retry after header", index=index))
```

### MCP server

`localize mcp` runs a read-only Model Context Protocol server over stdio. It exposes
`localize_rank` and `localize_context` to any MCP client.

```json
{
  "mcpServers": {
    "localize": {
      "command": "localize",
      "args": ["mcp"]
    }
  }
}
```

The same block works in Claude Desktop, Cursor, and OpenCode. No network, no writes.

## Behaviour

- Skips tests, virtual environments, build artefacts, `examples/`, and documentation by
  default.
- Indexes `docs_src/` only when the query mentions `docs_src`, documentation, a tutorial
  or an example (FastAPI-style documentation tasks).
- Indexes file paths and symbol names, so a path like `security/utils.py` matches an
  issue that names "security utils".
- Lets the best-matching symbol lift its file (`symbol_boost=0.25`), which prevents a
  precise function match from being diluted by a large module.
- Rewards a query token that matches a file stem (`path_boost=1.0`), so `fix(panel)`
  surfaces `panel.py`.
- Parses every `*.py` file up to 1 MB; unparsable files are skipped.
- Read-only. No network. No writes inside the repository.
- Deterministic ordering with explicit tie-breaks.
- JSON output carries `"schema_version": 1`.

## Limits

- Lexical BM25, not semantic embeddings. It rewards shared identifiers and error strings;
  it will miss a fix described only in different words.
- Python only. Multi-file features may need more than one query.
- Localization is not the same as correctness: the top-ranked file can still receive a
  wrong patch.
- The benchmark uses one snapshot per repository, not each task's exact base commit.

## Integrations

- **MCP**: `localize mcp` (see above).
- **Google ADK / Gemma 4 skill**: `submission_localizer_v2/skills/localize-code/`.
- **Any agent with shell access**: `localize context ...`.
- **Docker**: `docker build -t localize:0.1.0 -f docker/Dockerfile .` (the image runs as
  a non-root user; mount the repository read-only at `/workspace`).

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v   # 26/26
```

The suite covers the ranker, conditional docs indexing, the reusable index, context
budgets, the MCP protocol (including a stdio round-trip), the CLI, and the JSON schema.

## Benchmark

```bash
python benchmarks/issue_bench.py --mode auto --json-out benchmarks/results/issue_final.json
```

- [`docs/benchmark-issues.md`](docs/benchmark-issues.md) — 125 labeled issues, four
  configurations, per-repository results, failure modes, caveats.
- `benchmarks/self_bench.py` — older self-supervised benchmark; retained for
  reproducibility, not as primary evidence.

## Docs

- `docs/product-thesis.md`
- `docs/market.md`
- `docs/gtm.md`
- `docs/pricing.md`
- `docs/security.md`
- `docs/benchmark-issues.md`
- `docs/integrations.md`
- `STATUS.md`

## Licence

Apache 2.0. Derived from the `localize-code` skill in
`bsw0610/gemma4-swe-harness-audit`; see `NOTICE`.
