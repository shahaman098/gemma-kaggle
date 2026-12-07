# Gemma 4 Developer Agent — competition workspace

**Competition:** Google – The Gemma 4 Developer Agent Competition
**Deadline:** Dec 2, 2026, 23:59 UTC
**Status:** registered. Kaggle lists the November 26 baseline at **0.15**. The final
N submission (ref `59259494`) is queued; see the submission log below.

## Hard constraints

| Constraint | Value |
| --- | --- |
| Submissions | **1 per day**, up to 2 final submissions judged |
| Total agent time | 12 hours across the hidden evaluation, including sandbox setup |
| Per-task cap | **8 minutes** in the submitted N; **6.5 minutes** in the prepared budget-safe bundle |
| Model | one of four quantized Gemma 4 variants (we use 31B) |
| Context | 32,768 tokens (prompt + thinking + output) |
| Archive | < 3 GiB unpacked, no symlinks, declarative YAML agent configuration |
| Public LB | 58 tasks; one task ≈ 0.017 |

## Final candidate

`dist/submission_budget.zip` is the budget-safe V2 bundle: 31B, the measured prompt
and sampling configuration, and a **6.5-minute** task cap. Build it with
`python3 scripts/build_submission.py submission_final --out dist/submission_budget.zip`
(SHA-256 prefix `55f3e824c259e39a`). It is validated by the official offline checker
but was not submitted: the day's slot went to N before the budget analysis was
complete.

V2 tied N and Localizer v1 at 28/72 in the 8-minute development runs. Clipping the
V2 trace at 6.5 minutes keeps 25 of those 28 resolved tasks and projects 10.3 h for
120 tasks (11.1 h for 129), before sandbox setup. The exact 6.5-minute archive was
also run on 24 tasks: 8/24 passed, mean 321.3 s, which projects 11.5 h for 129 tasks.
The honest range is **10.3–11.5 h** for 129 tasks; the cap is at the edge of the
30-minute reserve, not comfortably inside it.

| Configuration | Passes | Mean agent time | Session timeouts |
| --- | ---: | ---: | ---: |
| V2, 6.5 minutes, 24 tasks | 8/24 | 321.3 s | 11 |
| Bounded-search V2, 6.5 minutes, 24 tasks | 8/24 | 288.5 s | 8 |

Per-task results are in `artifacts/kernels/out_finalist24/diag_summary.csv`. The
small sample limits what can be inferred about relative patch quality.

Localizer v3 stopped before evaluation because its notebook started on Python 3.13
while the competition wheelhouse requires Python 3.12.

## Submitted baseline

`submission/` is a single-agent, config-only bundle:

- 31B QAT model, no adapters (the sample adapters are dummy weights)
- 28 tool calls, **5 minutes**, 80 turns, 240 s command timeout
- thinking budget 4096
- tools: `run_command`, `read_file`, `edit_file`, `write_file`, `get_status`, `submit_patch`
- graph tools removed (public evidence: they rarely resolve and waste budget)
- task statement pinned at the end of the system prompt so it survives compaction

Build and check:

```bash
python3 scripts/build_submission.py submission --out dist/submission_baseline.zip
```

## Product: Localize

The competition work produced one shippable asset: a deterministic, offline
code-localization package. It is not a leaderboard trick; it is a standalone tool
for coding agents.

| Evidence | Result |
| --- | ---: |
| Labeled issue-to-file benchmark (125 tasks, 3 repos) | **50.4% hit@1, 81.6% hit@5** |
| Unit and integration tests | **26/26** |
| Wheel install on Python 3.9 and 3.12 | verified |
| MCP stdio server (`localize_rank`, `localize_context`) | verified |
| Context pack with line numbers and 12k budget | verified |
| Dockerfile | written; daemon unavailable to build here |

The benchmark, method, failure modes, and caveats are in
[`product/localize/docs/benchmark-issues.md`](product/localize/docs/benchmark-issues.md).
The product status and open questions are in
[`product/localize/STATUS.md`](product/localize/STATUS.md).

## Evidence notes

From public notebooks and writeups (see `artifacts/`):

- Top public LB is **0.24**; a large cluster sits at **0.22**; one task is ~0.017.
- Repeated submissions of identical files have produced different public scores.
  One team reported 0.15 and 0.24 for the same bundle, and 0.12–0.13 for a skill
  variant with a higher development score.
- An eight-minute cap can exceed the competition's 12-hour allowance. The
  account's five-minute baseline completed and scored 0.15.
- Graph/embedding tools are declared in many bundles but the prompts tell the model
  not to use them; public tests found no gain.
- Best public lineage: Budget-Fit → Budget-Aware v2 → 0.22 "3 tweaks" bundle
  (Apache 2.0, credited in `submission/NOTICE.md`).

## Public leaderboard standing (2026-12-02 18:20 UTC)

The public LB has **7,232 teams**. Scores are discrete; one task is ~0.017.

| Public score | Teams at score | Teams at or above |
| ---: | ---: | ---: |
| 0.25 | 1 | 1 |
| 0.24 | 21 | 22 |
| 0.22 | 162 | 184 |
| 0.20 | 802 | 986 |
| 0.18 | 1,460 | 2,446 |
| 0.17 | 1,308 | 3,754 |
| 0.15 | 923 | 4,677 |
| 0.13 | 123 | 4,800 |

Our submitted baseline (0.15) sits inside the 0.15 band, roughly rank
3,755–4,677 — mid-pack. N's expected public range (0.17–0.18) corresponds to
roughly rank 987–3,754, or the top 14–52%. Prize contention starts around 0.22
(top 184); the 0.24 cluster is 22 teams; only 0.25 is currently clear first.
Because our final submission is later than the existing 0.24 entries, a 0.24 tie
would lose the earliest-entry tie-break. A top-3 finish therefore needs a 0.25
draw or a private-LB reshuffle in our favour.

## Readiness

The full win-readiness analysis is in [`reports/WIN_READINESS.md`](reports/WIN_READINESS.md).
Short version: the submitted N is a top-14–52% entry by expected public score, not a
top-3 entry; the private leaderboard is a fresh ~58-task draw and the winner is the
maximum among 7,232 teams. The 12-hour budget is also at risk: N's 8-minute cap
projects **12.46 h** for 120 tasks and **13.40 h** for 129 tasks.

Supporting analysis:

- [`reports/FAILURE_ANALYSIS.md`](reports/FAILURE_ANALYSIS.md) — 44 unresolved tasks,
  failure categories, and the N-vs-V2 paired comparison.
- [`reports/BUDGET_LEDGER.md`](reports/BUDGET_LEDGER.md) — per-cap projections and the
  largest cap that fits the 12-hour budget with a 30-minute reserve.
- [`reports/POSTMORTEM.md`](reports/POSTMORTEM.md) — what worked, what failed, and the
  next-cycle plan.
- [`product/localize/`](product/localize/) — the production Localize package,
  125-task labeled benchmark, MCP server, and tests.

## Submission log

| Date (UTC) | Bundle | Public score | Notes |
| --- | --- | --- | --- |
| 2026-11-26 02:30 | 31B, 28 calls / 5 min | **0.15** | `sha256=38aa99fc230d8245`; complete |
| 2026-12-02 15:05 | 31B N, 28 calls / 8 min | pending | ref `59259494`; `sha256=7eb4fb1b94ca263c`; local 28/72 |
| 2026-12-02 (prepared) | 31B V2, 28 calls / 6.5 min | — | `dist/submission_budget.zip`, SHA-256 prefix `55f3e824c259e39a`; not submitted |

## Development results (72 published tasks, competition harness)

| Arm | Resolved /72 |
| --- | --- |
| Our 5-min bundle (submitted, 0.15) | 19 |
| N: official sample prompt, 8 min / 28 calls | **28** |
| V2: N + check every edit | 28 (4 vs 4 discordant, p=1.0) |
| Localizer v1: N + code-location skill | 28 (5 vs 5 discordant, p=1.0) |
| Localizer v2: docs-aware localizer | not evaluated — kernel got a T4, 31B bf16 cannot start |
| E4B zero-think | 7 |

### 12-hour budget risk (measured traces)

The 72-task traces give a per-task mean; extrapolating to the ~120–129 hidden tasks:

| Arm | Cap | Mean | 120-task projection | 129-task projection |
| --- | ---: | ---: | ---: | ---: |
| N (submitted) | 8.0 min | 373.9 s | **12.46 h** | **13.40 h** |
| V2 (prepared) | 6.5 min config, 8 min observed | 360.5 s | **12.02 h** | **12.92 h** |
| V2, 6.5-min clipping estimate | 6.5 min | — | **10.30 h** | **11.07 h** |

N's 8-minute cap is right at or above the 12-hour ceiling. If the hidden set is
closer to 129 tasks, N can lose the last few tasks to the global budget. V2 at
6.5 minutes has margin on the clipping estimate (10.3 h for 120 tasks) but its
observed 8-minute trace is still 12.02 h, so the margin depends on the cap actually
being enforced. This is the main structural weakness of the submitted bundle; it
cannot be changed after the daily slot is used.

