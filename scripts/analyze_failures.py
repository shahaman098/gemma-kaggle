#!/usr/bin/env python3
"""Analyze harness traces and project the 12-hour competition budget.

Reads the ``diag_summary.csv`` written by the evaluation harness and reports, per
arm: resolve rate, failure categories, latency, tool-call use, and a 120/129-task
projection. Also compares two arms task-by-task when both are present.

Usage
-----
    python scripts/analyze_failures.py \
        --csv artifacts/kernels/out_gemma4-agent-confirm-72/diag_summary.csv \
        --markdown reports/FAILURE_ANALYSIS.md

No third-party dependencies.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

TASK_COUNTS = (120, 129)


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def classify(row: dict) -> str:
    harness = (row.get("harness_error") or "").lower()
    if "timeout" in harness:
        return "timeout"
    try:
        patch_chars = int(row.get("patch_chars") or 0)
    except ValueError:
        patch_chars = 0
    if patch_chars == 0:
        return "empty_patch"
    try:
        exit_code = int(row.get("exit_code") or 0)
    except ValueError:
        exit_code = 0
    if exit_code != 0:
        return "tests_failed"
    return "unknown"


def summarize(rows: list[dict]) -> dict:
    resolved = [row for row in rows if str(row.get("resolved")).lower() == "true"]
    unresolved = [row for row in rows if str(row.get("resolved")).lower() != "true"]
    seconds = [float(row.get("seconds") or 0) for row in rows]
    calls = [int(float(row.get("tool_calls") or 0)) for row in rows]
    failures = Counter(classify(row) for row in unresolved)
    failure_tasks: dict[str, list[str]] = defaultdict(list)
    for row in unresolved:
        failure_tasks[classify(row)].append(row.get("task") or "unknown")
    resolved_calls = [int(float(row.get("tool_calls") or 0)) for row in resolved]
    unresolved_calls = [int(float(row.get("tool_calls") or 0)) for row in unresolved]
    return {
        "tasks": len(rows),
        "resolved": len(resolved),
        "resolve_rate": round(len(resolved) / len(rows), 4) if rows else 0.0,
        "failures": dict(failures),
        "failure_tasks": {key: sorted(value) for key, value in failure_tasks.items()},
        "seconds": {
            "mean": round(statistics.mean(seconds), 1) if seconds else 0.0,
            "median": round(statistics.median(seconds), 1) if seconds else 0.0,
            "p90": round(percentile(seconds, 0.90), 1) if seconds else 0.0,
            "max": round(max(seconds), 1) if seconds else 0.0,
        },
        "tool_calls": {
            "mean": round(statistics.mean(calls), 1) if calls else 0.0,
            "median": statistics.median(calls) if calls else 0,
            "max": max(calls) if calls else 0,
        },
        "resolved_tool_calls_mean": round(statistics.mean(resolved_calls), 1)
        if resolved_calls
        else 0.0,
        "unresolved_tool_calls_mean": round(statistics.mean(unresolved_calls), 1)
        if unresolved_calls
        else 0.0,
        "projections_hours": {
            str(count): round(statistics.mean(seconds) * count / 3600, 2)
            if seconds
            else 0.0
            for count in TASK_COUNTS
        },
        "projections_hours_median": {
            str(count): round(statistics.median(seconds) * count / 3600, 2)
            if seconds
            else 0.0
            for count in TASK_COUNTS
        },
    }


def paired(left: dict[str, dict], right: dict[str, dict]) -> dict:
    common = sorted(set(left) & set(right))
    both = sum(
        1
        for task in common
        if str(left[task].get("resolved")).lower() == "true"
        and str(right[task].get("resolved")).lower() == "true"
    )
    left_only = sum(
        1
        for task in common
        if str(left[task].get("resolved")).lower() == "true"
        and str(right[task].get("resolved")).lower() != "true"
    )
    right_only = sum(
        1
        for task in common
        if str(left[task].get("resolved")).lower() != "true"
        and str(right[task].get("resolved")).lower() == "true"
    )
    neither = len(common) - both - left_only - right_only
    return {
        "common_tasks": len(common),
        "both": both,
        "left_only": left_only,
        "right_only": right_only,
        "neither": neither,
        "left_only_tasks": [
            task
            for task in common
            if str(left[task].get("resolved")).lower() == "true"
            and str(right[task].get("resolved")).lower() != "true"
        ],
        "right_only_tasks": [
            task
            for task in common
            if str(left[task].get("resolved")).lower() != "true"
            and str(right[task].get("resolved")).lower() == "true"
        ],
    }


def load(path: Path) -> dict[str, dict[str, dict]]:
    arms: dict[str, dict[str, dict]] = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            arm = row.get("agent") or "unknown"
            task = row.get("task") or "unknown"
            arms[arm][task] = row
    return arms


def render_markdown(path: Path, arms: dict[str, dict[str, dict]]) -> str:
    lines = [
        "# Failure analysis and budget ledger",
        "",
        f"Source: `{path}`",
        "",
        "Generated by `scripts/analyze_failures.py`. Resolved means the harness reported",
        "all hidden tests passing. Timeout means the per-task wall clock expired.",
        "",
    ]
    summaries = {arm: summarize(list(rows.values())) for arm, rows in arms.items()}
    for arm, summary in summaries.items():
        lines += [
            f"## {arm}",
            "",
            f"- Tasks: **{summary['tasks']}**, resolved: **{summary['resolved']}** "
            f"({summary['resolve_rate']:.1%})",
            f"- Failures: {summary['failures']}",
            f"- Seconds: mean {summary['seconds']['mean']}, "
            f"median {summary['seconds']['median']}, p90 {summary['seconds']['p90']}, "
            f"max {summary['seconds']['max']}",
            f"- Tool calls: mean {summary['tool_calls']['mean']}, "
            f"median {summary['tool_calls']['median']}, max {summary['tool_calls']['max']}",
            f"- Tool calls, resolved vs unresolved: "
            f"{summary['resolved_tool_calls_mean']} vs {summary['unresolved_tool_calls_mean']}",
            "",
        ]
        for category, tasks in sorted(summary["failure_tasks"].items()):
            lines.append(f"- {category} ({len(tasks)}): {', '.join(tasks)}")
        lines += [
            "",
            "| Projection | 120 tasks | 129 tasks |",
            "| --- | ---: | ---: |",
            f"| Mean seconds | {summary['projections_hours']['120']} h | "
            f"{summary['projections_hours']['129']} h |",
            f"| Median seconds | {summary['projections_hours_median']['120']} h | "
            f"{summary['projections_hours_median']['129']} h |",
            "",
        ]
    arm_names = list(arms)
    if len(arm_names) >= 2:
        lines += ["## Paired comparison", ""]
        for left in arm_names:
            for right in arm_names:
                if left >= right:
                    continue
                comparison = paired(arms[left], arms[right])
                lines += [
                    f"**{left}** vs **{right}** on {comparison['common_tasks']} common tasks:",
                    "",
                    f"- both resolved: {comparison['both']}",
                    f"- {left} only: {comparison['left_only']}",
                    f"- {right} only: {comparison['right_only']}",
                    f"- neither: {comparison['neither']}",
                    "",
                ]
                if comparison["left_only_tasks"]:
                    lines.append(
                        f"- {left}-only tasks: {', '.join(comparison['left_only_tasks'])}"
                    )
                if comparison["right_only_tasks"]:
                    lines.append(
                        f"- {right}-only tasks: {', '.join(comparison['right_only_tasks'])}"
                    )
                lines.append("")
    lines += [
        "## Interpretation limits",
        "",
        "- A single 72-task draw; task-level differences of 1–2 are noise.",
        "- Wall-clock includes sandbox setup and harness overhead, so it is an upper bound",
        "  on model time but the correct input to the 12-hour competition budget.",
        "- The hidden set is reported as ~120 tasks; 129 is used as the pessimistic case.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="diag_summary.csv")
    parser.add_argument("--markdown", default=None, help="write Markdown here")
    parser.add_argument("--json", default=None, help="write JSON here")
    args = parser.parse_args(argv)

    path = Path(args.csv).expanduser()
    if not path.is_file():
        print(f"csv not found: {path}", file=sys.stderr)
        return 2
    arms = load(path)
    if not arms:
        print("no rows found", file=sys.stderr)
        return 2

    payload = {
        "source": str(path),
        "arms": {arm: summarize(list(rows.values())) for arm, rows in arms.items()},
    }
    names = list(arms)
    if len(names) >= 2:
        payload["paired"] = {
            f"{left}__vs__{right}": paired(arms[left], arms[right])
            for i, left in enumerate(names)
            for right in names[i + 1 :]
        }

    if args.json:
        out = Path(args.json).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    text = render_markdown(path, arms)
    if args.markdown:
        out = Path(args.markdown).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    if not args.markdown:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
