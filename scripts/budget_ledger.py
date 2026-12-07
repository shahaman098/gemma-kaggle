#!/usr/bin/env python3
"""Per-task budget ledger and cap simulator for the Gemma competition harness.

The competition gives a fixed wall-clock budget (12 h) across ~120 sequential
tasks. This script answers two questions from a trace:

1. At a given per-task cap, how many tasks fit and how many resolved tasks are
   lost to the cap?
2. What is the largest cap that fits the budget with a setup reserve?

The simulation is deliberately simple: a task that took longer than the cap is
assumed to be cut off and not resolved. That matches the harness behaviour seen
in the 5-minute run, where every capped task failed.

Usage
-----
    python scripts/budget_ledger.py \
        --csv artifacts/kernels/out_gemma4-agent-confirm-72/diag_summary.csv \
        --markdown reports/BUDGET_LEDGER.md
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

CAPS_MINUTES = (4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0)
TASK_COUNTS = (120, 129)
BUDGET_HOURS = 12.0
DEFAULT_RESERVE_MINUTES = 30.0


def load_rows(path: Path) -> dict[str, list[dict]]:
    arms: dict[str, list[dict]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            arms.setdefault(row.get("agent") or "unknown", []).append(row)
    return arms


def resolved(row: dict) -> bool:
    return str(row.get("resolved")).lower() == "true"


def simulate(rows: list[dict], cap_seconds: float, task_count: int) -> dict:
    resolved_rows = [row for row in rows if resolved(row)]
    kept = [row for row in resolved_rows if float(row.get("seconds") or 0) <= cap_seconds]
    # Time actually consumed: capped tasks spend the cap, others spend their
    # observed time. Project the 72-task sample to the full task count.
    spent = sum(min(float(row.get("seconds") or 0), cap_seconds) for row in rows)
    projected_seconds = spent / len(rows) * task_count if rows else 0.0
    return {
        "cap_minutes": round(cap_seconds / 60, 2),
        "resolved_kept": len(kept),
        "resolved_total": len(resolved_rows),
        "resolved_lost": len(resolved_rows) - len(kept),
        "projected_hours": round(projected_seconds / 3600, 2),
        "fits_120": projected_seconds / 3600 <= BUDGET_HOURS,
        "fits_129": projected_seconds / 3600 * (129 / 120) <= BUDGET_HOURS,
    }


def max_safe_cap(rows: list[dict], task_count: int, reserve_minutes: float) -> float:
    usable = BUDGET_HOURS - reserve_minutes / 60
    # Binary search on the cap in seconds, 1-second resolution.
    low, high = 60.0, 900.0
    for _ in range(40):
        mid = (low + high) / 2
        spent = sum(min(float(row.get("seconds") or 0), mid) for row in rows)
        projected = spent / len(rows) * task_count / 3600 if rows else 0.0
        if projected <= usable:
            low = mid
        else:
            high = mid
    return low


def render(path: Path, arms: dict[str, list[dict]], reserve: float) -> str:
    lines = [
        "# Budget ledger",
        "",
        f"Source: `{path}`",
        "",
        f"Budget: **{BUDGET_HOURS:.0f} h** across **120** tasks (pessimistic: 129).",
        f"Reserve for sandbox setup and harness overhead: **{reserve:.0f} min**.",
        "",
        "The simulation assumes a task cut off by the cap does not resolve, which is",
        "what the 5-minute run showed. It is an upper bound on the loss: a task that",
        "ran long might still have resolved with a smaller edit.",
        "",
    ]
    for arm, rows in arms.items():
        seconds = [float(row.get("seconds") or 0) for row in rows]
        lines += [
            f"## {arm}",
            "",
            f"- Observed tasks: {len(rows)}",
            f"- Mean / median / p90: {statistics.mean(seconds):.0f}s / "
            f"{statistics.median(seconds):.0f}s / "
            f"{sorted(seconds)[int(0.9 * (len(seconds) - 1))]:.0f}s",
            f"- Resolved: {sum(resolved(row) for row in rows)}/{len(rows)}",
            "",
            "| Cap (min) | Resolved kept | Lost to cap | Projected 120-task hours | Fits 12 h |",
            "| ---: | ---: | ---: | ---: | :---: |",
        ]
        for cap in CAPS_MINUTES:
            result = simulate(rows, cap * 60, 120)
            lines.append(
                f"| {cap:.1f} | {result['resolved_kept']}/{result['resolved_total']} | "
                f"{result['resolved_lost']} | {result['projected_hours']:.2f} | "
                f"{'yes' if result['fits_120'] else 'no'} |"
            )
        safe_120 = max_safe_cap(rows, 120, reserve)
        safe_129 = max_safe_cap(rows, 129, reserve)
        lines += [
            "",
            f"Largest cap that fits with reserve: **{safe_120 / 60:.2f} min** for 120 "
            f"tasks, **{safe_129 / 60:.2f} min** for 129 tasks.",
            "",
        ]
    lines += [
        "## What the ledger says",
        "",
        "- The observed mean is already at or above the 6-minute-per-task line.",
        "- A cap that merely matches the mean still leaves no room for the slow tail;",
        "  the safe cap is set by the projected total, not by the mean.",
        "- Any next-cycle bundle should be tested at the safe cap, not at 8 minutes,",
        "  and should record the same per-task ledger.",
        "",
        "## Limits",
        "",
        "- One 72-task sample; the hidden set may be faster or slower.",
        "- The simulation does not model partial credit or a late-but-correct patch.",
        "- Setup time is a reserve constant, not a measured per-task value.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--markdown", default=None)
    parser.add_argument("--json", default=None)
    parser.add_argument("--reserve-minutes", type=float, default=DEFAULT_RESERVE_MINUTES)
    args = parser.parse_args(argv)

    path = Path(args.csv).expanduser()
    if not path.is_file():
        raise SystemExit(f"csv not found: {path}")
    arms = load_rows(path)
    payload = {
        "source": str(path),
        "budget_hours": BUDGET_HOURS,
        "reserve_minutes": args.reserve_minutes,
        "arms": {
            arm: {
                "tasks": len(rows),
                "resolved": sum(resolved(row) for row in rows),
                "caps": {
                    str(cap): simulate(rows, cap * 60, 120) for cap in CAPS_MINUTES
                },
                "max_safe_cap_minutes_120": round(max_safe_cap(rows, 120, args.reserve_minutes) / 60, 2),
                "max_safe_cap_minutes_129": round(max_safe_cap(rows, 129, args.reserve_minutes) / 60, 2),
            }
            for arm, rows in arms.items()
        },
    }
    if args.json:
        out = Path(args.json).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    text = render(path, arms, args.reserve_minutes)
    if args.markdown:
        out = Path(args.markdown).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
