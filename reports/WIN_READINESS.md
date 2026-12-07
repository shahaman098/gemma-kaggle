# Win Readiness — Gemma 4 Developer Agent

**Date:** 2026-12-02 18:40 UTC
**Deadline:** 2026-12-02 23:59 UTC
**Verdict:** **Not ready to win. Will not win this competition except through an
effectively impossible variance event.** The correct remaining play is to protect
the best final placement and convert the work into the product and next cycle.

---

## 1. Where we actually stand

The public leaderboard has **7,232 teams**. Scores are discrete; one task is
~0.017.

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

- **Submitted baseline (0.15):** rank ~3,755–4,677 — middle of the field.
- **N, expected 0.17–0.18:** rank ~987–3,754 — top 14–52%.
- **Prize contention:** top 3 only. The top 22 teams are at 0.24; one is at 0.25.
- **Tie-break:** our final submission is later than the existing 0.24 entries, so
  a 0.24 tie loses. A top-3 finish needs 0.25 or a private-LB reshuffle.

## 2. Why winning is effectively impossible

The private leaderboard is a fresh ~58–60-task draw. The winner is the maximum
draw among thousands of teams, not the team closest to the public mean.

Binomial tail, n = 58:

| True rate | P(≥14/58) | P(≥15/58) | P(≥18/58) | P(≥20/58) |
| ---: | ---: | ---: | ---: | ---: |
| 0.17 | 10.5% | 5.8% | 0.62% | 0.10% |
| 0.18 | 14.8% | 8.7% | 1.13% | 0.20% |
| 0.20 | 26.0% | 16.9% | 3.10% | 0.71% |
| 0.22 | 39.7% | 28.4% | 7.04% | 2.00% |

Now the max-of-many effect. If even the 184 teams at 0.22+ have a true rate of
only 0.17, the probability that at least one of them draws 15/58 is **99.998%**.
At a true rate of 0.18 it is **100%** to four decimal places. So:

1. A 0.25 private score is almost certainly **not unique**.
2. The winning private score will be well above 0.25.
3. Our chance of drawing 18+/58 at a true 0.18 is ~1.1%; 20+ is ~0.2%.
4. Even those draws are unlikely to be the global maximum.

The honest probability of first place is **well under 0.1%**, and the
probability of any main prize is similarly negligible. This is not a pessimistic
guess; it follows from the size of the field and the public score distribution.

## 3. Readiness checklist

| Requirement for a winning entry | Status |
| --- | --- |
| Measured 5-task gain over the field | **No.** N is 28/72; the field's top is 0.24–0.25 public. |
| 12-hour total budget fit | **No.** N's 8-min cap projects 12.46 h (120 tasks) and 13.40 h (129 tasks). |
| Localizer edge validated at 72 tasks | **No.** v1 tied N; v2's confirmation kernel crashed on a T4. |
| Small-model bonus entry | **No.** E4B 7/72 and never submitted. |
| Paper track | **Closed** on 2026-11-12. |
| Final selections locked | **Pending.** N is pending; baseline is 0.15. |
| Public standing | **Top 14–52% expected**, not top 3. |

## 4. The 12-hour budget problem

Measured from the 72-task traces:

| Arm | Cap | Mean | 120-task projection | 129-task projection |
| --- | ---: | ---: | ---: | ---: |
| N (submitted) | 8.0 min | 373.9 s | **12.46 h** | **13.40 h** |
| V2 (prepared) | 6.5 min config, 8 min observed | 360.5 s | **12.02 h** | **12.92 h** |

N is at or over the ceiling. If the hidden set is closer to 129 tasks, the last
few tasks may not run. V2 was the safer ship; the daily slot is gone.

## 5. Full HackForge audit

Run: `engine/runs/2026-12-02-gemma-kaggle-2026-4`
Stages: 20 candidates, 4 collision-shortlisted, **1 judged finalist**.

### What survived the hard gates

Only two concepts passed all hard gates:

1. **`c1-budget-ledger-01` — Marginal-Value Task Budget Ledger.** Per-task
   posterior over resolve probability vs spend; UCB stopping; abandon hard tasks;
   replayable ledger.
2. **`c2-delta-gate-02` — Differential Replay Patch Gate with Honest Abstention.**
   Baseline-vs-candidate replay; per-check delta matrix; accept only if a target
   flips fail-to-pass and no regression flips pass-to-fail; otherwise abstain with
   a witness.

### What happened to them

- **`c2-delta-gate-02` was killed by collision.** HackForge found
  `imthi16/proofmerge` and `byemir/PatchPilot` as near-identical Meta Global AI
  projects (same user, problem, differential replay mechanism, and accept/block
  action). The collision auditor judged the delta matrix and witness incremental.
- **`c1-budget-ledger-01` was the only judged finalist.** The red team then listed
  ten fatal flaws and granted **no conditional acceptance**:
  - the posterior/UCB/ledger cannot honestly live in declarative YAML;
  - "spend two calls on easy tasks, abandon hard ones" is a one-line prompt;
  - n≈1 per task makes the statistics theatrical;
  - the backup is the same concept, so there is no risk diversification;
  - the build/demo timeline is a fantasy for the remaining window.

### Why the other 18 failed

- **`required_technology_fit`**: the core computation was not materially tied to
  Gemma 4 or the ADK bundle. This killed c1–c6 and all mutation-round ideas.
- **`data_viability` / collision**: our N and E4B seeds were judged to be
  published configuration cards with no differentiated mechanism.
- **`demo_fit` / `delivery_feasible`**: several ideas could not be demonstrated
  or built before the deadline.

### The useful signal

HackForge's own crowding map names the underexplored areas:

- deterministic edit-verification and self-check loops validated against the
  official harness;
- small-model E4B/E2B zero-think configurations;
- per-task adaptive time and call budgeting;
- failure-surface minimisation and variance reduction.

The two gate-passing ideas are exactly those areas. The pipeline then killed one
for collision and rejected the other by red team. That is a **process null
result**, not evidence that no viable idea exists.

### Winner patterns worth keeping

- Reliability engineer, not product builder: a low-variance resolved-task
  pipeline that survives identical-run disagreement.
- Trusted-patch maintainer: minimal, test-backed diffs.
- Failure-injection repro synthesis.
- Deterministic verification kernel around the model.
- Minimal-evidence context reconstruction.
- Trace-first root-cause diagnosis.
- Adaptive per-task budget allocation.

### Full-pipeline rerun attempts

The first full rerun (`...-5`) failed in `cross_concepts`: the provider omitted the
required `opportunity_id` after three attempts. The crossing loop already falls back
to the assigned `(opportunity, mechanism)` pair, so the schema requirement was an
over-constraint; `search.py` was patched to keep the fields but stop requiring them.

The second rerun (`...-6`) got through research, opportunity discovery, mechanism
mining, and concept crossing (11 candidates), then failed in `mutation_round_1`
because the provider returned an empty response instead of JSON. The 11 candidates
it did generate were mostly budget/token partitioning and patch-shrinking ideas;
the most relevant was **Merge-Grade Minimum** — oracle-gated hunk shrinking under a
12-hour ledger. None was validated.

The third attempt (`...-7`) failed the same way at concurrency 1 with live research
off. The completed `...-4` audit remains the authoritative HackForge result: 20
candidates, 2 gate-passers, 1 judged finalist, red-team rejection.

## 6. What would change the verdict

A winning entry needs all four:

1. **A measured 5-task gain** over N on a powered paired eval (3 seeds × 72 tasks
   or 200+ tasks; McNemar p < 0.05).
2. **A 12-hour-safe bundle**: 6.5-minute cap, early-submit nudge, 28 calls, 80
   turns, validated on ~129 tasks.
3. **A validated differentiator**: Localize v2 only if it wins the powered test;
   otherwise a deterministic patch-verification loop with a genuinely different
   capability from proofmerge/PatchPilot.
4. **A second, independent final entry** so one failed idea does not forfeit both
   judged slots.

## 7. What to do now

### Next 5 hours

1. Sign in to Kaggle and explicitly select **N** and the **0.15 baseline** as the
   two final submissions. Do not rely on auto-selection while N is pending.
2. Watch N's status. If it completes at ≥0.15, it is the lead entry; the baseline
   is the fallback.
3. Do not submit anything else, do not use a second account, and do not edit the
   bundle.

### Next cycle

1. Build the powered eval first. Do not run another 72-task single-draw
   experiment and call it evidence.
2. Analyze the 44 unresolved N tasks and fix the top failure mode.
3. Re-run the 12-hour projection before any submission.
4. Test Localize v2 and the delta gate on the powered harness; ship only the one
   with a ≥4-task gain.
5. If targeting the small-model bonus, require E4B ≥20/72 before spending a slot.

### Product

Localize remains the real asset: 9/9 tests, installable CLI, offline/read-only,
and a real case (`fastapi_14492`) where the docs-aware ranker puts the gold file
#1. The next 90 days are the benchmark, three integrations, ten design partners,
and one paired pilot — not another leaderboard draw.

## 8. Caveats

- The public LB is ~50% of the test data; the private standings can move.
- The binomial model assumes independent tasks and a constant per-task rate; real
  tasks are correlated, so the tails are approximate.
- The true rates of the top teams are unknown; their public scores are max-of-n
  draws, not true skill.
- The conclusion does not depend on these details: with 184 teams at 0.22+ and
  7,232 total, a single 0.17–0.18 entry is not a plausible global maximum.
