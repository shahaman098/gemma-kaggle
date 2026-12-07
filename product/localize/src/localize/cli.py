"""CLI for deterministic, offline code localization."""
from __future__ import annotations

import argparse
import json
import sys

from .context import build_context
from .ranker import __version__, format_text, rank, to_dict


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="localize",
        description="Rank a Python repository's files, functions and classes against an issue text.",
    )
    parser.add_argument("--version", action="version", version=f"localize {__version__}")
    sub = parser.add_subparsers(dest="command")

    rank_parser = sub.add_parser("rank", help="rank symbols against a query")
    rank_parser.add_argument("query", nargs="*", help="issue text (or use --query / stdin)")
    rank_parser.add_argument("--query", dest="query_opt", help="issue text")
    rank_parser.add_argument("--root", default=None, help="repository root (default: auto-detect)")
    rank_parser.add_argument("--top", type=int, default=15, help="number of symbols (default 15)")
    rank_parser.add_argument("--files", type=int, default=5, help="number of files (default 5)")
    rank_parser.add_argument("--max-chars", type=int, default=4000, help="text output cap")
    rank_parser.add_argument(
        "--symbol-boost",
        type=float,
        default=0.25,
        help="weight of the best matching symbol when ranking its file (default 0.25)",
    )
    rank_parser.add_argument(
        "--path-boost",
        type=float,
        default=1.0,
        help="bonus per query token that matches a file stem (default 1.0)",
    )
    rank_parser.add_argument(
        "--definition-boost",
        type=float,
        default=1.5,
        help="bonus when a symbol named in the issue is defined in a file (default 1.5)",
    )
    rank_parser.add_argument("--json", action="store_true", help="emit JSON")
    docs = rank_parser.add_mutually_exclusive_group()
    docs.add_argument("--include-docs", action="store_true", help="always index docs_src/")
    docs.add_argument("--no-docs", action="store_true", help="never index docs_src/")

    context_parser = sub.add_parser(
        "context", help="emit a line-numbered Markdown context pack for an agent"
    )
    context_parser.add_argument("query", nargs="*", help="issue text (or use --query / stdin)")
    context_parser.add_argument("--query", dest="query_opt", help="issue text")
    context_parser.add_argument("--root", default=None, help="repository root")
    context_parser.add_argument("--top-files", type=int, default=3, help="files to include (default 3)")
    context_parser.add_argument(
        "--max-chars", type=int, default=12_000, help="output cap (default 12000)"
    )
    context_parser.add_argument(
        "--symbol-boost",
        type=float,
        default=0.25,
        help="weight of the best matching symbol when ranking its file",
    )
    context_parser.add_argument("--out", default=None, help="write to a file instead of stdout")

    sub.add_parser("mcp", help="run the Model Context Protocol stdio server")
    return parser


def _query(args: argparse.Namespace) -> str:
    query = getattr(args, "query_opt", None) or " ".join(getattr(args, "query", []))
    if not query.strip():
        query = sys.stdin.read()
    return query.strip()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "mcp":
        from .mcp import serve

        serve()
        return 0
    if args.command == "context":
        query = _query(args)
        if not query:
            print("localize: empty query", file=sys.stderr)
            return 2
        try:
            text = build_context(
                args.root,
                query,
                top_files=args.top_files,
                max_chars=args.max_chars,
                symbol_boost=args.symbol_boost,
            )
        except ValueError as exc:
            print(f"localize: {exc}", file=sys.stderr)
            return 2
        if args.out:
            with open(args.out, "w", encoding="utf-8") as handle:
                handle.write(text)
        else:
            print(text)
        return 0
    if args.command != "rank":
        parser.print_help()
        return 2

    query = _query(args)
    if not query:
        print("localize: empty query", file=sys.stderr)
        return 2

    include_docs = True if args.include_docs else False if args.no_docs else None
    try:
        result = rank(
            args.root,
            query,
            top=args.top,
            top_files=args.files,
            include_docs=include_docs,
            symbol_boost=args.symbol_boost,
            path_boost=args.path_boost,
            definition_boost=args.definition_boost,
        )
    except ValueError as exc:
        print(f"localize: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(to_dict(result), indent=2))
    else:
        print(format_text(result, max_chars=args.max_chars))
    return 0 if (result.files or result.symbols) else 1


if __name__ == "__main__":
    raise SystemExit(main())
