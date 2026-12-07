"""Build a compact, line-numbered context pack for a coding agent.

The ranker answers "which files?". An agent also needs "which lines, and in what
order?" This module turns a ranking into a bounded Markdown pack that can be
pasted into a prompt or returned from an MCP tool.
"""
from __future__ import annotations

import os
from pathlib import Path

from .ranker import Index, Result, build_index, wants_docs

DEFAULT_MAX_CHARS = 12_000
MAX_LINES_PER_SYMBOL = 80
HEADER_LINES = 25


def _read_lines(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def _symbol_spans(
    index: Index, result: Result, path: str, limit: int = 2
) -> list[tuple[int, int, str]]:
    """Line ranges for the best-ranked symbols in ``path``."""
    by_name = {
        symbol.name: symbol for symbol in index.symbols if symbol.path == path
    }
    spans: list[tuple[int, int, str]] = []
    for hit in result.symbols:
        if hit.path != path or not hit.name:
            continue
        symbol = by_name.get(hit.name)
        if symbol is None:
            continue
        length = max(1, len(symbol.text.splitlines()))
        end = symbol.line + min(length, MAX_LINES_PER_SYMBOL) - 1
        spans.append((symbol.line, end, symbol.name))
        if len(spans) >= limit:
            break
    return spans


def _numbered(lines: list[str], start: int, end: int) -> list[str]:
    start = max(1, start)
    end = min(len(lines), end)
    width = len(str(end))
    return [f"{n:>{width}}  {lines[n - 1]}" for n in range(start, end + 1)]


def build_context(
    root: str | os.PathLike | None,
    query: str,
    top_files: int = 3,
    max_chars: int = DEFAULT_MAX_CHARS,
    include_docs: bool | None = None,
    symbol_boost: float = 0.25,
    index: Index | None = None,
) -> str:
    """Return a deterministic Markdown context pack, capped at ``max_chars``."""
    if max_chars < 200:
        raise ValueError("max_chars must be at least 200")
    query = query.strip()
    if not query:
        raise ValueError("query must not be empty")

    if index is None:
        docs_ok = wants_docs(query) if include_docs is None else include_docs
        index = build_index(root, include_docs=docs_ok)
    result = index.query(
        query, top=top_files * 3, top_files=top_files, symbol_boost=symbol_boost
    )
    if not result.files:
        return f"# Localize context\n\nNo Python files matched: {query}\n"

    out: list[str] = [
        "# Localize context",
        "",
        f"Query: {query}",
        f"Files scanned: {result.files_scanned}",
        "",
        "Read the highest-ranked file first. The pack is a starting point, not a patch.",
        "",
    ]
    for file_hit in result.files:
        path = Path(index.root) / file_hit.path
        lines = _read_lines(path)
        if not lines:
            continue
        out.append(f"## {file_hit.path}  (score {file_hit.score:.3f})")
        out.append("")
        out.append("```python")
        emitted = 0
        spans = _symbol_spans(index, result, file_hit.path) or [
            (1, HEADER_LINES, "")
        ]
        for start, end, _name in spans:
            out.extend(_numbered(lines, start, end))
            out.append("")
            emitted += max(0, end - start + 1)
            if emitted >= MAX_LINES_PER_SYMBOL:
                break
        out.append("```")
        out.append("")
        if sum(len(line) + 1 for line in out) >= max_chars:
            break

    text = "\n".join(out)
    if len(text) > max_chars:
        text = text[: max_chars - 20].rsplit("\n", 1)[0] + "\n... [truncated]\n"
    return text
