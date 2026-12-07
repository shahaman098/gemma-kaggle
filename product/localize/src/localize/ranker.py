"""Deterministic, offline code localization.

BM25 over Python AST spans. No index, no model, no network, no writes.
"""
from __future__ import annotations

import ast
import collections
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

__version__ = "0.1.0"

SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", "env",
    "build", "dist", ".tox", ".nox", ".mypy_cache", ".pytest_cache", "site-packages",
    "docs", "doc", "tests", "test", "testing", "benchmarks", "examples", "example",
}
DOC_SRC = "docs_src"
DOC_WORDS = ("docs_src", "documentation", "tutorial", "example")
TEST_FILE = re.compile(r"(^test_.*|.*_test)\.py$")
TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
CAMEL = re.compile(r"_|(?<=[a-z0-9])(?=[A-Z])")
STOP = set("""the a an and or of to in for is are be this that with on as it by not if from at we can should when use
using was were has have had but so do does did into than then there their them they you your our its also only
self none true false return def class import""".split())
MAX_FILE_BYTES = 1_000_000


@dataclass(frozen=True)
class Symbol:
    path: str
    line: int
    name: str
    text: str


@dataclass
class Hit:
    path: str
    line: int | None
    name: str | None
    score: float


@dataclass
class Result:
    root: str
    query: str
    files_scanned: int
    symbols_scanned: int
    include_docs: bool
    files: list[Hit] = field(default_factory=list)
    symbols: list[Hit] = field(default_factory=list)


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for word in TOKEN.findall(text):
        parts = [p for p in CAMEL.split(word) if p]
        for token in [word] + (parts if len(parts) > 1 else []):
            token = token.lower()
            if len(token) > 1 and token not in STOP:
                out.append(token)
    return out


def wants_docs(query: str) -> bool:
    lowered = query.lower()
    return any(word in lowered for word in DOC_WORDS)


def find_root(given: str | os.PathLike | None = None) -> Path:
    if given and Path(given).is_dir():
        return Path(given).resolve()
    candidates = ["/workspace", os.environ.get("PWD", "")] + os.environ.get(
        "PYTHONPATH", ""
    ).split(os.pathsep)
    for candidate in candidates:
        if candidate and (Path(candidate) / ".git").is_dir():
            return Path(candidate).resolve()
    for candidate in candidates:
        if candidate and Path(candidate).is_dir():
            return Path(candidate).resolve()
    return Path.cwd()


def iter_python_files(root: Path, include_docs: bool = False) -> Iterator[Path]:
    skip = SKIP_DIRS if include_docs else SKIP_DIRS | {DOC_SRC}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames if d not in skip and not d.startswith(".")
        )
        for name in sorted(filenames):
            if not name.endswith(".py") or TEST_FILE.match(name):
                continue
            path = Path(dirpath) / name
            try:
                if path.stat().st_size <= MAX_FILE_BYTES:
                    yield path
            except OSError:
                continue


def iter_units(root: Path, include_docs: bool = False) -> Iterator[tuple[str, int, str | None, str]]:
    """Yield (relative path, line, qualified name, text) for files and defs/classes."""
    for path in iter_python_files(root, include_docs=include_docs):
        rel = os.path.relpath(path, root)
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source)
        except (SyntaxError, ValueError, OSError):
            continue
        lines = source.splitlines()
        yield rel, 1, None, source
        stack: list[tuple[ast.AST, str]] = [(tree, "")]
        while stack:
            node, prefix = stack.pop()
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    qualified = f"{prefix}.{child.name}" if prefix else child.name
                    start = min([child.lineno] + [d.lineno for d in child.decorator_list])
                    end = getattr(child, "end_lineno", None) or start
                    yield rel, child.lineno, qualified, "\n".join(lines[start - 1 : end])
                    stack.append((child, qualified))
                else:
                    stack.append((child, prefix))


def _bm25_scores(
    terms: Iterable[str],
    counts: list[collections.Counter],
    k1: float = 1.2,
    b: float = 0.75,
) -> list[float]:
    """BM25 over pre-tokenized term counts.

    Counts are supplied by :class:`Index` so repeated queries against the same
    repository do not re-tokenize every file.
    """
    unique_terms = list(dict.fromkeys(terms))
    n = len(counts) or 1
    lengths = [sum(c.values()) for c in counts]
    avg = sum(lengths) / n or 1.0
    df = collections.Counter(word for c in counts for word in c)
    scores: list[float] = []
    for c, length in zip(counts, lengths):
        score = 0.0
        for word in unique_terms:
            if word in c:
                idf = math.log(1 + (n - df[word] + 0.5) / (df[word] + 0.5))
                score += idf * c[word] * (k1 + 1) / (
                    c[word] + k1 * (1 - b + b * length / avg)
                )
        scores.append(score)
    return scores


def bm25(query_terms: Iterable[str], docs: list[str], k1: float = 1.2, b: float = 0.75) -> list[float]:
    """BM25 over raw documents. Kept as a public helper; prefer :class:`Index`."""
    return _bm25_scores(query_terms, [collections.Counter(tokenize(doc)) for doc in docs], k1, b)


@dataclass
class Index:
    """A parsed, tokenized snapshot of a repository.

    Building the index costs one AST parse per file. Agents often ask several
    localization questions about the same checkout; reusing an index keeps the
    second and later queries fast and deterministic.
    """

    root: str
    include_docs: bool
    files: list[tuple[str, str]] = field(repr=False)
    symbols: list[Symbol] = field(repr=False)
    file_counts: list[collections.Counter] = field(repr=False)
    symbol_counts: list[collections.Counter] = field(repr=False)
    stem_tokens: list[set[str]] = field(repr=False)

    def query(
        self,
        query: str,
        top: int = 15,
        top_files: int = 5,
        symbol_boost: float = 0.25,
        docs_weight: float = 1.0,
        path_boost: float = 1.0,
        definition_boost: float = 1.5,
    ) -> Result:
        if top < 1 or top_files < 1:
            raise ValueError("top and top_files must be positive")
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")
        if not self.files:
            return Result(self.root, query, 0, 0, self.include_docs)

        terms = tokenize(query)
        file_scores = _bm25_scores(terms, self.file_counts)
        symbol_scores = _bm25_scores(terms, self.symbol_counts)
        if symbol_boost:
            # A file is a weak bag of words. If one function inside it matches
            # the issue strongly, that is better evidence than many scattered
            # matches across the file, so let the best symbol lift its file.
            best_in_file: dict[str, float] = {}
            for symbol, score in zip(self.symbols, symbol_scores):
                if score > best_in_file.get(symbol.path, 0.0):
                    best_in_file[symbol.path] = score
            for i, (path, _) in enumerate(self.files):
                file_scores[i] += symbol_boost * best_in_file.get(path, 0.0)
        if definition_boost and not self.include_docs:
            # A symbol named in the issue is more likely to be defined in the
            # fix site than merely used there. Boost the defining file.
            terms_set = set(terms)
            definitions: dict[str, set[str]] = {}
            for symbol in self.symbols:
                short = symbol.name.split(".")[-1]
                if len(short) < 4 or short.startswith("_") or short.lower() in STOP:
                    continue
                if short.lower() in terms_set:
                    definitions.setdefault(short.lower(), set()).add(symbol.path)
            positions = {path: i for i, (path, _) in enumerate(self.files)}
            for paths in definitions.values():
                for path in paths:
                    position = positions.get(path)
                    if position is not None:
                        file_scores[position] += definition_boost
        if path_boost:
            # Issue titles often name the module ("fix(panel)"). BM25 over the
            # whole file dilutes that one word, so reward an exact file-stem
            # match directly.
            terms_set = set(terms)
            for i, stem_terms in enumerate(self.stem_tokens):
                overlap = len(stem_terms & terms_set)
                if overlap:
                    file_scores[i] += path_boost * overlap
        if self.include_docs and docs_weight != 1.0:
            # Docs are useful evidence but rarely the only fix site. Let callers
            # keep them in the candidate set without letting them crowd out the
            # library file the patch probably touches.
            prefix = DOC_SRC + "/"
            for i, (path, _) in enumerate(self.files):
                if path.startswith(prefix):
                    file_scores[i] *= docs_weight
            for i, symbol in enumerate(self.symbols):
                if symbol.path.startswith(prefix):
                    symbol_scores[i] *= docs_weight

        file_order = sorted(
            range(len(self.files)), key=lambda i: (-file_scores[i], self.files[i][0])
        )
        file_hits = [
            Hit(self.files[i][0], None, None, round(file_scores[i], 6))
            for i in file_order[:top_files]
            if file_scores[i] > 0
        ]

        seen: set[tuple[str, str | None]] = set()
        symbol_hits: list[Hit] = []
        for i in sorted(
            range(len(self.symbols)),
            key=lambda i: (-symbol_scores[i], self.symbols[i].path, self.symbols[i].line),
        ):
            if symbol_scores[i] <= 0:
                break
            key = (self.symbols[i].path, self.symbols[i].name)
            if key in seen:
                continue
            seen.add(key)
            symbol_hits.append(
                Hit(
                    self.symbols[i].path,
                    self.symbols[i].line,
                    self.symbols[i].name,
                    round(symbol_scores[i], 6),
                )
            )
            if len(symbol_hits) >= top:
                break

        return Result(
            self.root,
            query,
            len(self.files),
            len(self.symbols),
            self.include_docs,
            file_hits,
            symbol_hits,
        )


def build_index(root: str | os.PathLike | None, include_docs: bool = False) -> Index:
    """Parse and tokenize a repository once, for one or more queries."""
    base = find_root(root)
    files: list[tuple[str, str]] = []
    symbols: list[Symbol] = []
    for rel, line, name, text in iter_units(base, include_docs=include_docs):
        if name is None:
            files.append((rel, text))
        else:
            symbols.append(Symbol(rel, line, name, text))
    return Index(
        root=str(base),
        include_docs=include_docs,
        files=files,
        symbols=symbols,
        # Include the path and symbol name in the scored document. A file named
        # `security/utils.py` should match an issue that says "security utils"
        # even when the body never repeats those words.
        file_counts=[
            collections.Counter(tokenize(f"{rel}\n{text}")) for rel, text in files
        ],
        symbol_counts=[
            collections.Counter(tokenize(f"{symbol.path} {symbol.name}\n{symbol.text}"))
            for symbol in symbols
        ],
        stem_tokens=[
            set(tokenize(os.path.splitext(os.path.basename(path))[0]))
            for path, _ in files
        ],
    )


def rank(
    root: str | os.PathLike | None,
    query: str,
    top: int = 15,
    top_files: int = 5,
    include_docs: bool | None = None,
    symbol_boost: float = 0.25,
    docs_weight: float = 1.0,
    path_boost: float = 1.0,
    definition_boost: float = 1.5,
) -> Result:
    if top < 1 or top_files < 1:
        raise ValueError("top and top_files must be positive")
    query = query.strip()
    if not query:
        raise ValueError("query must not be empty")
    docs_ok = wants_docs(query) if include_docs is None else include_docs
    return build_index(root, include_docs=docs_ok).query(
        query,
        top=top,
        top_files=top_files,
        symbol_boost=symbol_boost,
        docs_weight=docs_weight,
        path_boost=path_boost,
        definition_boost=definition_boost,
    )


def format_text(result: Result, max_chars: int = 4000) -> str:
    out = [f"Likely files (BM25 over {result.files_scanned} non-test files):"]
    out += [f"  {hit.path}" for hit in result.files]
    out.append(f"Likely functions/classes (of {result.symbols_scanned}):")
    out += [f"  {hit.path}:{hit.line}  {hit.name}" for hit in result.symbols]
    return "\n".join(out)[:max_chars]


def to_dict(result: Result) -> dict:
    return {
        "schema_version": 1,
        "root": result.root,
        "query": result.query,
        "files_scanned": result.files_scanned,
        "symbols_scanned": result.symbols_scanned,
        "include_docs": result.include_docs,
        "files": [
            {"path": h.path, "score": h.score} for h in result.files
        ],
        "symbols": [
            {"path": h.path, "line": h.line, "name": h.name, "score": h.score}
            for h in result.symbols
        ],
    }
