#!/usr/bin/env python3
"""Labeled issue-to-file benchmark for Localize.

Unlike ``self_bench.py`` (which derives queries from docstrings and therefore
leaks identifiers), this benchmark uses real SWE-bench-style problem statements
and the files actually changed by the gold patch. The ranker never sees the
patch; the patch is only used to build the label set.

Usage
-----
    python benchmarks/issue_bench.py --repos-root ../../bench/repos
    python benchmarks/issue_bench.py --mode no-docs --json-out /tmp/v1.json

Exit code is 0 on a completed run, 2 on a configuration error. A low score is
not an error: this is a measurement tool, not a test.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

# Allow running from a source checkout without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from localize.ranker import build_index, wants_docs  # noqa: E402

REPO_DIRS = {
    "fastapi/fastapi": "fastapi",
    "Textualize/rich": "rich",
    "psf/requests": "requests",
    "encode/httpx": "httpx",
}
TEST_PATH = re.compile(
    r"(^|/)(tests?|testing|benchmarks?)/|(^|/)test_[^/]*\.py$|(^|/)[^/]*_test\.py$"
)


@dataclass
class TaskResult:
    instance_id: str
    repo: str
    query_chars: int
    gold: list[str]
    ranked: list[str]
    best_rank: int | None
    seconds: float
    docs_indexed: bool
    error: str = ""


@dataclass
class Metrics:
    n: int = 0
    hit1: int = 0
    hit3: int = 0
    hit5: int = 0
    hit10: int = 0
    reciprocal_rank: float = 0.0
    mean_best_rank: float = 0.0
    docs_indexed: int = 0
    misses: int = 0

    def add(self, best_rank: int | None) -> None:
        self.n += 1
        if best_rank is None:
            self.misses += 1
            return
        if best_rank <= 1:
            self.hit1 += 1
        if best_rank <= 3:
            self.hit3 += 1
        if best_rank <= 5:
            self.hit5 += 1
        if best_rank <= 10:
            self.hit10 += 1
        self.reciprocal_rank += 1.0 / best_rank
        self.mean_best_rank += best_rank

    def to_dict(self) -> dict:
        n = self.n or 1
        return {
            "tasks": self.n,
            "hit@1": round(self.hit1 / n, 4),
            "hit@3": round(self.hit3 / n, 4),
            "hit@5": round(self.hit5 / n, 4),
            "hit@10": round(self.hit10 / n, 4),
            "mrr@10": round(self.reciprocal_rank / n, 4),
            "mean_best_rank": round(self.mean_best_rank / max(1, self.n - self.misses), 2),
            "docs_indexed_tasks": self.docs_indexed,
            "ranked_tasks": self.n - self.misses,
            "misses": self.misses,
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    here = Path(__file__).resolve()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        default=None,
        help="tasks.jsonl path (default: search upward for data/tasks.jsonl)",
    )
    parser.add_argument(
        "--repos-root",
        default=str(here.parents[3] / "bench" / "repos"),
        help="directory containing fastapi/, rich/, requests/, httpx/",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "docs", "no-docs"],
        default="auto",
        help="auto = docs indexed only when the issue mentions docs (v2 behaviour)",
    )
    parser.add_argument("--limit", type=int, default=0, help="evaluate at most N tasks")
    parser.add_argument("--offset", type=int, default=0, help="skip the first N tasks")
    parser.add_argument("--top-files", type=int, default=10, help="files ranked per task")
    parser.add_argument(
        "--symbol-boost",
        type=float,
        default=0.25,
        help="weight of the best matching symbol when ranking its file (0 disables)",
    )
    parser.add_argument("--json-out", default=None, help="write full per-task JSON here")
    parser.add_argument("--show-failures", type=int, default=10, help="print N worst tasks")
    parser.add_argument(
        "--docs-weight",
        type=float,
        default=1.0,
        help="multiplier for docs_src/ files when docs are indexed",
    )
    parser.add_argument(
        "--path-boost",
        type=float,
        default=1.0,
        help="bonus per query token that matches a file stem",
    )
    parser.add_argument(
        "--definition-boost",
        type=float,
        default=1.5,
        help="bonus when a symbol named in the issue is defined in a file",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def find_tasks(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise SystemExit(f"tasks file not found: {path}")
        return path
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "data" / "tasks.jsonl"
        if candidate.is_file():
            return candidate
    raise SystemExit("could not find data/tasks.jsonl; pass --tasks")


def load_tasks(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def gold_files(patch: str, root: Path) -> list[str]:
    """Source files changed by the patch that exist in the checkout."""
    seen: list[str] = []
    for line in patch.splitlines():
        match = re.match(r"^\+\+\+ b/(.+)$", line)
        if not match:
            continue
        path = match.group(1).strip()
        if path == "/dev/null" or not path.endswith(".py") or TEST_PATH.search(path):
            continue
        if path not in seen and (root / path).is_file():
            seen.append(path)
    return seen


def mode_to_include_docs(mode: str) -> bool | None:
    return {"auto": None, "docs": True, "no-docs": False}[mode]


def run(args: argparse.Namespace) -> int:
    tasks_path = find_tasks(args.tasks)
    repos_root = Path(args.repos_root).expanduser().resolve()
    if not repos_root.is_dir():
        raise SystemExit(f"repos root not found: {repos_root}")
    include_docs = mode_to_include_docs(args.mode)

    rows = load_tasks(tasks_path)
    rows = rows[args.offset :]
    if args.limit:
        rows = rows[: args.limit]

    results: list[TaskResult] = []
    skipped_no_repo = skipped_no_gold = 0
    started = time.monotonic()
    indexes: dict[tuple[str, bool], object] = {}

    for position, row in enumerate(rows, 1):
        repo = row.get("repo", "")
        checkout = repos_root / REPO_DIRS.get(repo, repo.split("/")[-1])
        if not checkout.is_dir():
            skipped_no_repo += 1
            continue
        gold = gold_files(row.get("patch", ""), checkout)
        if not gold:
            skipped_no_gold += 1
            continue
        query = (row.get("problem_statement") or "").strip()
        if not query:
            skipped_no_gold += 1
            continue
        task_started = time.monotonic()
        error = ""
        try:
            docs_ok = wants_docs(query) if include_docs is None else include_docs
            cache_key = (str(checkout), docs_ok)
            index = indexes.get(cache_key)
            if index is None:
                index = build_index(checkout, include_docs=docs_ok)
                indexes[cache_key] = index
            result = index.query(
                query,
                top=args.top_files,
                top_files=args.top_files,
                symbol_boost=args.symbol_boost,
                docs_weight=args.docs_weight,
                path_boost=args.path_boost,
                definition_boost=args.definition_boost,
            )
            ranked = [hit.path for hit in result.files]
            docs_indexed = result.include_docs
        except Exception as exc:  # noqa: BLE001 - benchmark records, never crashes the run
            ranked = []
            docs_indexed = bool(include_docs)
            error = f"{type(exc).__name__}: {exc}"
        elapsed = time.monotonic() - task_started
        best = next((i + 1 for i, path in enumerate(ranked) if path in gold), None)
        results.append(
            TaskResult(
                instance_id=row.get("instance_id", f"task-{position}"),
                repo=repo,
                query_chars=len(query),
                gold=gold,
                ranked=ranked,
                best_rank=best,
                seconds=round(elapsed, 3),
                docs_indexed=docs_indexed,
                error=error,
            )
        )
        if not args.quiet and position % 10 == 0:
            print(f"  {position}/{len(rows)} tasks...", file=sys.stderr)

    overall = Metrics()
    per_repo: dict[str, Metrics] = {}
    for item in results:
        overall.add(item.best_rank)
        overall.docs_indexed += int(item.docs_indexed)
        bucket = per_repo.setdefault(item.repo, Metrics())
        bucket.add(item.best_rank)
        bucket.docs_indexed += int(item.docs_indexed)

    elapsed = time.monotonic() - started
    payload = {
        "benchmark": "issue-to-file-v1",
        "tasks_file": str(tasks_path),
        "repos_root": str(repos_root),
        "mode": args.mode,
        "include_docs": include_docs,
        "top_files": args.top_files,
        "symbol_boost": args.symbol_boost,
        "docs_weight": args.docs_weight,
        "path_boost": args.path_boost,
        "definition_boost": args.definition_boost,
        "evaluated": len(results),
        "skipped_no_repo": skipped_no_repo,
        "skipped_no_gold": skipped_no_gold,
        "seconds": round(elapsed, 2),
        "overall": overall.to_dict(),
        "per_repo": {repo: metrics.to_dict() for repo, metrics in sorted(per_repo.items())},
        "tasks": [
            {
                "instance_id": item.instance_id,
                "repo": item.repo,
                "query_chars": item.query_chars,
                "gold": item.gold,
                "ranked": item.ranked,
                "best_rank": item.best_rank,
                "seconds": item.seconds,
                "docs_indexed": item.docs_indexed,
                "error": item.error,
            }
            for item in results
        ],
    }

    if args.json_out:
        out = Path(args.json_out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if not args.quiet:
        print_console(payload, results, args.show_failures)
    return 0


def print_console(payload: dict, results: list[TaskResult], show_failures: int) -> None:
    print(
        f"Localize issue benchmark | mode={payload['mode']} | "
        f"{payload['evaluated']} tasks | {payload['seconds']}s"
    )
    print(
        f"skipped: no repo={payload['skipped_no_repo']}, "
        f"no gold file in checkout={payload['skipped_no_gold']}"
    )
    header = f"{'repo':22} {'n':>4} {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'hit@10':>7} {'MRR':>6} {'mean':>6}"
    print(header)
    print("-" * len(header))
    rows = [("ALL", payload["overall"])] + list(payload["per_repo"].items())
    for name, metrics in rows:
        print(
            f"{name:22} {metrics['tasks']:>4} {metrics['hit@1']:>6.3f} "
            f"{metrics['hit@3']:>6.3f} {metrics['hit@5']:>6.3f} "
            f"{metrics['hit@10']:>7.3f} {metrics['mrr@10']:>6.3f} "
            f"{metrics['mean_best_rank']:>6.2f}"
        )
    errors = [item for item in results if item.error]
    if errors:
        print(f"\nerrors: {len(errors)} (first: {errors[0].instance_id}: {errors[0].error})")
    failures = sorted(
        (item for item in results if item.best_rank is None or item.best_rank > 5),
        key=lambda item: (item.best_rank is not None, item.best_rank or 10**9),
    )
    if show_failures and failures:
        print(f"\nworst {min(show_failures, len(failures))} tasks:")
        for item in failures[:show_failures]:
            rank_text = f"rank {item.best_rank}" if item.best_rank else "miss"
            gold = item.gold[0] if item.gold else "?"
            top = item.ranked[0] if item.ranked else "-"
            print(f"  {item.instance_id:24} {rank_text:9} gold={gold} top={top}")


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
