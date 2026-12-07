#!/usr/bin/env python3
"""Self-supervised localization benchmark.

Samples documented functions, uses each docstring (with the function name removed) as the
query, and measures whether the function itself appears in the top-k ranked symbols.

This is not a substitute for a labeled issue benchmark. It measures whether the lexical
ranker can recover a symbol from its own description without seeing its name.
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from localize import rank, tokenize  # noqa: E402

SKIP = {".git", "__pycache__", ".venv", "venv", "build", "dist", "node_modules", "tests"}


def collect(root: Path, min_doc: int = 60) -> list[tuple[str, str, str]]:
    cases: list[tuple[str, str, str]] = []
    for path in sorted(root.rglob("*.py")):
        if any(part in SKIP or part.startswith(".") for part in path.relative_to(root).parts):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except (SyntaxError, OSError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            doc = ast.get_docstring(node) or ""
            if len(doc) < min_doc:
                continue
            query = re.sub(re.escape(node.name), " ", doc, flags=re.IGNORECASE)
            if len(tokenize(query)) < 5:
                continue
            cases.append((str(path.relative_to(root)), node.name, query))
    return cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", help="repository to benchmark")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    cases = collect(root)[: args.limit]
    if not cases:
        print("no documented functions found")
        return 1

    hits = {1: 0, 5: 0, 15: 0}
    missing = 0
    for path, name, query in cases:
        result = rank(root, query, top=args.top, top_files=5, include_docs=False)
        ranked = [(hit.path, hit.name) for hit in result.symbols]
        if not ranked:
            missing += 1
        try:
            position = ranked.index((path, name)) + 1
        except ValueError:
            position = None
        for k in hits:
            if position is not None and position <= k:
                hits[k] += 1

    n = len(cases)
    print(f"root: {root}")
    print(f"cases: {n} (documented functions, query = docstring minus function name)")
    for k in (1, 5, 15):
        print(f"hit@{k}: {hits[k]}/{n} = {hits[k] / n:.1%}")
    print(f"no ranked symbols: {missing}/{n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
