# Post-mortem and next-cycle plan

**Competition:** Google — The Gemma 4 Developer Agent Competition (Kaggle)
**Deadline:** 2026-12-02 23:59 UTC
**Result:** N submitted (ref `59259494`), still pending at 19:24 UTC. Local score
28/72. Baseline 0.15 is the fallback. No prize contention.

---

## 1. What we actually shipped

| Entry | Config | Local | Public | Status |
| --- | --- | ---: | ---: | --- |
| Baseline | 31B QAT, 28 calls, 5 min, 6 tools | 19/72 | **0.15** | Complete |
| N | 31B QAT, 28 calls, 8 min, 80 turns, 9 tools, thinking 4096 | **28/72** | pending | Submitted 15:05 UTC |
| V2 | N + bounded prompt, 6.5 min | 28/72 | not submitted | Prepared |
| Localizer v1 | N + localize skill | 28/72 | not submitted | Tied |
| Localizer v2 | docs-aware localize skill | not evaluated | not submitted | T4 crash |
| E4B | zero-think, 28 calls, 8 min | 7/72 | not submitted | Rejected |

The only scored submission is the 0.15 baseline. N is the best measured arm at
28/72, a 9-task gain over baseline on the local set, but its 8-minute cap projects
over the 12-hour budget.

## 2. What went right

1. **The official sample was the right base.** Nine tools, 28 calls, thinking 4096,
   and the sample prompt produced 28/72. Every custom arm that tied it added
   complexity without a measured gain.
2. **The harness was real.** 72 tasks, per-task traces, hidden-test grading, and a
   validator that caught the `submission.zip` naming rule before it cost the slot.
3. **The localizer case was real.** On `fastapi_14492`, the docs-aware ranker puts
   the gold file at rank 1 where v1 misses it. That is one case, not a trend.
4. **The product survived the competition.** Localize is now an installable package
   with 26 tests, a 125-task labeled benchmark, an MCP server, and a context pack.

## 3. What went wrong

### 3.1 The budget was never solved

The 72-task traces:

| Arm | Mean | Median | p90 | 120-task projection (mean) | 129-task projection (mean) |
| --- | ---: | ---: | ---: | ---: | ---: |
| N (8 min) | 373.9s | 402.5s | 488.8s | **12.46 h** | **13.40 h** |
| V2 (6.5 min config, 8 min observed) | 360.5s | 363.9s | 485.1s | **12.02 h** | **12.92 h** |

Both exceed 12 hours on the mean. The 8-minute cap is the direct cause: 24 of N's
44 failures are timeouts. Capping at 6.5 minutes would have kept 21 of 28 resolved
tasks and projected 10.7 h for 120 tasks, but that arm was never run at 6.5 on the
full 72.

The deeper mistake: we optimized resolve rate at a fixed 72-task sample and treated
the 12-hour budget as a footnote. In a sequential-budget competition, the budget is
a first-class constraint. The next cycle must select the cap first, then optimize
within it.

### 3.2 One draw was treated as evidence

N, V2, and localizer v1 all scored 28/72. The paired comparison is 24 both, 4 N-only,
4 V2-only — a dead tie. We still spent the day's only slot on N because it was
already submitted and the alternatives had no powered evidence. That was the right
call given the information, but the information was inadequate.

A 72-task single draw cannot distinguish a 2-task difference. Any next-cycle claim
needs 3 seeds or 200+ tasks and a paired test.

### 3.3 The localizer confirmation failed on infrastructure

Localizer v2's 72-task kernel was assigned a T4, and the 31B bf16 model requires
compute capability 8.0+. The engine failed at init and produced no result. The fix
is to pin `machine_shape: NvidiaL4` in the kernel metadata and assert the GPU
capability before loading the model. This is a process failure, not a model failure.

### 3.4 The small-model bonus was left on the table

E4B zero-think scored 7/72. That is not competitive even for the $10k small-model
bonus, which needs the best E4B/E2B final entry. The arm was never submitted. If the
next cycle targets the bonus, it needs a real E4B result (≥20/72) before spending a
slot.

### 3.5 HackForge produced a process null result

Three full reruns:

| Run | Outcome |
| --- | --- |
| `...-4` | Completed: 20 candidates, 2 gate-passers, 1 judged finalist. |
| `...-5` | Failed in `cross_concepts`: model omitted `opportunity_id`. Schema over-constraint fixed. |
| `...-6` | 11 concepts generated; failed in `mutation_round_1` on empty JSON. |
| `...-7` | Failed the same way at concurrency 1 with live research off. |

The completed run's finalist (Marginal-Value Task Budget Ledger) was rejected by
its own red team with ten fatal flaws and no conditional acceptance. The second
gate-passer (Differential Replay Patch Gate) was killed by collision with
`proofmerge` and `PatchPilot`. The other 18 failed `required_technology_fit`,
data viability, or demo feasibility.

The useful output is the crowding map: deterministic edit verification, small-model
zero-think, adaptive budgeting, and failure-surface minimisation are underexplored.
The pipeline's own gates then rejected the two candidates in those areas. That is a
tooling limitation to fix, not a reason to stop reading the map.

## 4. What we would do differently

1. **Set the cap from the budget before any 72-task run.** For 120 tasks and a
   30-minute reserve, the ledger says 7.3 minutes; for 129 tasks, 6.5 minutes.
   Choose 6.5 and never run an 8-minute arm again.
2. **Power the evaluation.** 3 seeds × 72 tasks, or 200+ tasks, with a paired
   McNemar test. Require p < 0.05 and a ≥4-task gain before shipping.
3. **Analyze failures before adding features.** 24 of 44 N failures are timeouts;
   16 are test failures with a non-empty patch. The second group is where a
   verification loop can help. The first group is a budget problem, not a prompt
   problem.
4. **Pin the GPU and assert capability.** L4 only; fail fast with a clear message.
5. **Keep one independent second entry.** Two final selections are worthless if
   both are the same idea.

## 5. Next cycle: concrete plan

### Week 1 — measurement

- [ ] Run N and V2 at 5.5, 6.0, and 6.5 minutes on the same 72 tasks, 3 seeds.
- [ ] Record per-task seconds, tool calls, timeouts, and resolve status.
- [ ] Compute paired deltas with McNemar; publish the confidence intervals.
- [ ] Re-run the budget ledger with the measured caps and a 30-minute reserve.

**Gate:** a cap that projects ≤11.5 h for 129 tasks and loses ≤2 resolved tasks
versus 8 minutes. If no cap qualifies, reduce max turns or calls, not just time.

### Week 2 — failure-mode fixes

- [ ] Cluster the 16 non-timeout failures by missing test, wrong file, wrong edit,
      and environment error.
- [ ] Add one deterministic verification step: run the targeted test after the edit,
      and if it fails, spend one repair call. Measure on the same 72 tasks.
- [ ] Add one localization step only if the benchmark predicts a gain: the shipped
      Localize default puts a gold file in the top 5 on 81.6% of 125 labeled issues.
- [ ] Do not add a graph tool, a multi-agent hierarchy, or a dashboard.

**Gate:** ≥4-task gain at p < 0.05 over the best budget-matched arm.

### Week 3 — second entry and packaging

- [ ] Build an independent E4B/E2B arm. Require ≥20/72 before it is a finalist.
- [ ] Validate both finalists with the official `adk_submission` validator.
- [ ] Pin `machine_shape: NvidiaL4` and add a GPU capability preflight.
- [ ] Submit the best arm, keep the second slot for the independent arm.

### Product track (parallel)

- [ ] Publish the 125-task benchmark (50.4% hit@1, 81.6% hit@5) and the 26-test package.
- [ ] Add an import-graph reranker for sibling modules; measure on the same tasks.
- [ ] Run 5 design-partner interviews with agent teams.
- [ ] Build and scan the Docker image in CI.
- [ ] Publish `localize-code` 0.1.0 once the name is available.

## 6. Honest verdict

We were ready to compete, not ready to win. The gap was not one clever idea; it was
five tasks of measured quality and a budget that fit. We had neither. The next cycle
wins only if the first experiment is a powered, budget-matched comparison — not
another single 72-task draw.
