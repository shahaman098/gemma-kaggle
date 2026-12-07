
## [0]
# Why Your Leaderboard Can't See a 3-Point Gain
### Evaluation validity for Gemma 4 software-engineering agents: noise, power, leaky statements and context compaction

**Syed Mobassir Hossain** · [Hiperdyne Corporation](https://hiperdyne.com/)
Companion notebook to our paper (Kaggle Gemma 4 Developer Agent Paper Track writeup: https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/too-small-to-see-resolution-limits-leaky-stateme). Author short name: **Mobassir**.

*Experiments were run on GPU servers provided by Hiperdyne Corporation (https://hiperdyne.com/). This notebook is CPU-only: every number below is recomputed from the attached dataset in a few seconds.*

---

> **TL;DR.** We spent six weeks trying to improve a Gemma 4 31B coding agent with on-policy preference tuning (DPO LoRA) and with failure-driven prompt rules. Both produced paired local gains of roughly 2–3.5 points on hundreds of tasks. None of them was visible on the 58-task public leaderboard. This notebook shows why, with data you can reuse.
>
> 1. **The leaderboard cannot resolve gains this small.** Identical file sets re-scored on the board vary by σ ≈ 1.5 tasks per draw. Telling apart two agents that differ by one task (≈1.7 points) at 80% power needs **18–37 draws per arm**. The whole board agrees: teams in the 0.22+ band have made a median of 21 submissions, against 5 for the field (Section 3.4).
> 2. **Local seed discordance predicts that noise.** If a fraction *d* of tasks flips between two seeds, one draw on *n* tasks has SD ≈ √(nd/2). A base-rate correction gives 1.4–1.5 tasks, consistent with the board's 1.53; the naive 1.92 also falls inside the measured CI, so this is a consistency check, not a validation.
> 3. **Preference tuning's local gain sits mostly on statements that restate the fix.** On both holdouts the gain is larger for PR-body statements (pooled +5.8 vs +1.8 points), though the interaction is not significant (CI −1.5 to +9.4). A leak-flag split shows the same pattern on the mined holdout only.
> 4. **Context compaction goes with failure, and the obvious fix backfires.** About 80% of runs exceed the harness's 14,336-token compaction threshold, and solve rates drop from ~80% (no compaction) to ~30% (≥2). Part of that gradient is task difficulty, but not all of it: controlling for difficulty, the odds of solving still halve after one compaction (OR 0.50, 95% CI 0.35–0.64) and fall further after two or more (OR 0.39, 0.29–0.50), against 0.29 and 0.10 uncontrolled. Re-sent reasoning drives the context growth, yet dropping it made the agent slower and time out more.
> 5. **Cheap changes fix mechanical failures, not wrong fixes.** An intervention ledger of every change we measured shows prompt rules cutting empty patches from 16 to 6 per run and a halved thinking budget cutting timeouts from 10 to 2, while most remaining failures are wrong patches.

> **Update v3 (16 Nov 2026).** Section 3.4 now uses a fresh leaderboard snapshot (5,840 teams, 48,085 submissions) next to the 10 Nov one, so you can see the board move in six days. New Section 6.2 reports a negative result: a LoRA distilled from stronger open-model trajectories lowered teacher NLL threefold but made the agent much worse, and we show the two cheap checks that would have caught it.

### Contents
1. [Setting](#1)
2. [The dataset: 4,207 mined tasks from 64 permissive repositories](#2)
3. [Leaderboard noise and statistical power](#3)
4. [Study T: on-policy trajectory DPO](#4)
5. [Study R, the intervention ledger and failure taxonomy](#5)
6. [Context compaction and the reasoning re-send trade-off](#6) (new in v3: [6.2 a negative result on teacher distillation](#62))
7. [Practical checklist for competitors](#7)
8. [Build your own fresh tasks with the miner](#8)
9. [Citation, licence and acknowledgments](#9)

## [3]
<a id="1"></a>
## 1. Setting

The [Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent) competition fixes the model (Gemma 4 31B instruction-tuned, QAT int4, served by vLLM on 4×L4), the agent runtime (Google ADK with shell, file, patch and code-graph tools) and the scorer. Participants submit a **declarative bundle**: a system prompt, sampling settings, per-task budgets (we used 28 tool calls and 8 minutes per task) and optional LoRA adapters. A submission is scored once on a hidden set of private-repository Python issues. The public leaderboard shows **58 tasks**, so one task is worth 1.72 points.

When the only things you can change are text, sampling and adapters, every improvement is small. Small improvements meet a small test set: that is the problem this notebook studies.

**Agent labels** used below (same as the paper):

| Label | Description |
|---|---|
| **B** | The public Budget-Fit single-agent bundle (W. E. Henao), a strong public baseline |
| **B+R**, **B+R2** | B plus failure-driven prompt rules, versions 1 and 2 (Study R) |
| **P** | B's configuration with our own prompt; base of every adapter |
| **A1, A2, A3** | On-policy trajectory-DPO LoRA adapters trained on P's own rollouts (Study T) |
| **B+A1** | Adapter A1 loaded on top of B |
| **P0** | An earlier prompt of ours |

## [4]
<a id="2"></a>
## 2. The dataset: 4,207 mined tasks from 64 permissive repositories

Our CPU-only miner turns merged commits that change both source and tests into SWE-bench-style tasks. A task survives only if the gold patch resolves it **2/2** times, the empty patch **0/2** times, and no test in its pass sets is flaky. Competition repositories and 17 out-of-distribution evaluation repositories are excluded, and every evaluation split is repository-disjoint from every training pool.

## [7]
Two properties matter for everything that follows:

* **Statement informativeness.** Our mined holdout is dominated by *concrete* statements (code, reproduction, expected behaviour). The Google-profile holdout is far terser, closer to what private-repository issues look like.
* **Leak flags.** A string-matching heuristic flags statements that share a code line, identifier, literal or test name with the gold patch. Flagged tasks are much easier, and Section 4 shows they carry most of the tuning gain.

A random example task:

## [10]
<a id="3"></a>
## 3. Leaderboard noise and statistical power

### 3.1 How noisy is one leaderboard draw?

The cleanest measurement is to score **the same files** repeatedly. A public census of competition notebooks (Afshar, CC BY 4.0) traced 40 scored versions to the exact files they submit; six file sets were scored at least twice. Pooling their within-set variance with our two identical-file draws of adapter A1 gives the per-draw SD σ.

## [12]
The public Budget-Fit bundle **B** alone was scored 10 times by other teams (plus once by us): it spans 8–11 tasks, i.e. **0.14 to 0.19** on the board, with zero change in the files.

### 3.2 Predicting the noise from local seeds (Eq. 2)

Each hidden task *i* is solved with some probability $p_i$. One draw on $n$ tasks then has variance $\sum_i p_i(1-p_i)$. Two seeds of the same agent disagree on task *i* with probability $2p_i(1-p_i)$, so the observed discordance $d$ estimates $\tfrac{2}{n}\sum_i p_i(1-p_i)$, which gives

$$\mathrm{SD}_{\text{draw}} \;\approx\; \sqrt{\frac{n\,d}{2}} \qquad (2)$$

Because discordance scales with $p(1-p)$, a $d$ measured on easy local tasks overstates noise on a harder hidden set. We rescale by $p_h(1-p_h)/p_\ell(1-p_\ell)$, with $p_\ell$ the local solve rate and $p_h$ the leaderboard rate.

## [14]
#### Per-group check

Each recurring census file set has its own solve rate *m*, so the base-rate model predicts a slightly different SD for each (paper Eq. 2 with $d = 2\rho\,m(1-m)$, $\rho = 0.26$ from two local calibrations). Below, measured SDs with 95% chi-square intervals against both models, for the four groups with three or more draws. Code: `code/analysis/noise_by_group.py`.

## [16]
### 3.3 How many draws does a decision need? (Eqs. 3–4)

To detect a difference of $\delta$ tasks between two agents at two-sided $\alpha=0.05$ and 80% power, with per-draw SD $\sigma$:

$$N_{\text{per arm}} \;=\; \frac{2\,(z_{1-\alpha/2}+z_{1-\beta})^2\,\sigma^2}{\delta^2} \qquad (3)$$

And the smallest solve-rate difference a **single-draw** comparison on $n$ tasks can resolve is

$$\delta_{\min} \;\approx\; (z_{1-\alpha/2}+z_{1-\beta})\sqrt{\frac{d}{n}} \;\approx\; 2.8\sqrt{\frac{d}{n}} \qquad (4)$$

## [19]
**Reading the plots.** With σ ≈ 1.5, an agent that is truly one task better beats its rival in a single draw only about two times in three. A decision rule of "submit both, keep the higher score" is close to a coin flip for the gains that prompt and adapter work typically produce.

## [20]
### 3.4 The whole leaderboard shows the same thing: top scores track the number of submissions

Sections 3.1–3.3 used a few dozen repeated draws. The public leaderboard itself is a much larger experiment: on 16 November 2026 it held **5,840 teams and 48,085 submissions** (10 November: 5,275 and 40,304), and Kaggle shows each team's *best* public score. If one draw has σ ≈ 1.5 tasks, a team that submits many times should climb the board by drawing again, with no better agent.

`results/leaderboard_bands_2026-11-16.csv` and `..._2026-11-10.csv` hold anonymous aggregates of the board on both dates (displayed score, number of submissions, number of teams; no team names). Displayed scores are truncated to two decimals, so tasks solved = ⌈58 × score⌉.

The **best-of-k reference** below asks: if *every* team simply re-submitted the public Budget-Fit bundle **B** (mean 10 tasks, σ = 1.53, Section 3.1) as many times as it actually submitted, how many would show 13 tasks or more (the 0.22 band and above)?

## [22]
**Reading the table.** Of 989 teams with a single submission, one is at 13 tasks or more; among teams with more than 40 submissions, about one in five is (18%). The median team in the 0.22+ band has made 22 submissions, against 5 for the field.

**Six days later.** Between 10 and 16 November the board gained 7,781 submissions, and the 13+ band grew from 88 to 115 teams, while the top score stayed at 17 tasks. The band grows as teams draw again; the ceiling does not move.

The reference line is far *above* the observed bars: if everyone had only re-submitted the public baseline, luck alone would have put about 1,730 teams in the top band, where the board shows 115 (10 Nov: about 1,490 against 88). So the band can be reached **without any agent better than the public baseline**; a place in it is not evidence of one. (Most teams also spend submissions on variants that are worse than B or that fail, which is why the observed share is lower than the reference. This is a reference, not a fitted model.) The single team at 17 tasks is the only score the reference does not reach.

For anyone choosing final submissions, the practical reading is the one in Section 3.3: rank *configurations* by their mean over draws, never by one draw's public score.

## [23]
<a id="4"></a>
## 4. Study T: on-policy trajectory DPO

We logged exact served token ids from P's own rollouts, labelled them by hidden tests, and paired a resolved rollout against an unresolved rollout **of the same task**. The trajectory-level loss (IRPO-style DPO with an NLL anchor) is

$$\mathcal{L} = w\Big[\,\mathrm{softplus}\big(-\beta\,[(S_\pi-S_{\text{ref}})(\tau^{c})-(S_\pi-S_{\text{ref}})(\tau^{r})]\big) \;-\; \lambda\,\frac{S_\pi(\tau^{c})}{W_c}\Big] \qquad (1)$$

where $S(\tau)$ sums weighted token log-probabilities over all turns (thought tokens weight 0.2, action tokens 1.0), β = 0.1, λ = 1. LoRA rank 16 on all attention and MLP projections of the frozen int4 checkpoint the scorer serves.

## [25]
The gain is real on our holdouts (task-level sign test p ≈ 0.008), but each single seed on a single holdout is inconclusive. That is the first warning sign: **a gain that needs two holdouts × two seeds to show up locally cannot show up in one 58-task draw.**

### 4.1 Where does the gain come from? Statement source and leakage

Statements come from the linked issue, else the PR body, else the commit message. PR bodies often restate the fix. We split A1's gain by source and test the interaction (PR body vs other) with a task bootstrap. Code: `code/analysis/statement_source.py`.

## [28]
By source, the gain is larger for PR-body statements on **both** holdouts (pooled +5.8 vs +1.8 points), but the interaction CI includes zero, so this is a consistent lead, not a proven effect. The string-matching leak flag, which overlaps PR bodies, shows the pattern on the mined holdout only. (Its flagged counts 87 and 80 coincide with the seed totals by chance.) But it fits the leaderboard outcome: hidden private-repository issues are mostly terse, and **A1 scored 9 and 9 against P's 8**, a +1 task difference whose 95% CI (with σ = 1.53, one P draw) is roughly [−2.7, +4.7] tasks.

> **Winner's curse note.** The mined holdout was examined many times during development (about 18 looks). Any variant selected on it, including the best adapter, is biased upward on that holdout.

## [29]
<a id="5"></a>
## 5. Study R: failure-driven prompt rules

We classified failures of B on FreshSWE-297 (public third-party tasks, not redistributed here) and wrote mechanical rules against them: edit before the call budget runs out, no repeated reads or greps, small exact edits, recovery from malformed tool calls, one compile-and-test check before submitting (B+R). B+R2 keys the edit deadline to the harness's own "calls remaining" warning and asks for short reasoning between calls.

> **In-sample caveat.** The rules were derived from B's first run on these same 297 tasks, so the first comparison is in-sample. Replicate runs on fresh seeds are the honest estimate.

## [32]
B+R and B+R2 gained about **+1 to +4 points per run** locally, roughly one leaderboard task. B+R then scored 10, exactly B's mean over 11 draws. That is what Section 3 predicts: the board was never going to see it.

## [33]
### 5.1 Intervention ledger: what helped locally, and at what cost

Every change we measured, in one table (the paper's Table 5). Each row is a paired comparison on the same tasks: Δ is the solve-rate difference in points with a 95% task-bootstrap CI (10,000 resamples; runs averaged per task first). Side effects are per run: empty patches (excluding timed-out runs), 8-minute session timeouts and mean wall time per task. The leaderboard (LB) column is tasks solved of 58 for the change versus its control, where we spent an upload. Code: `code/analysis/ledger.py`.

## [35]
**Reading the ledger.** Only the adapter's pooled holdout gain excludes zero; every prompt or budget change is a 1–3 point local gain whose CI touches zero, and none is visible at 58 tasks. The useful signal is in the side-effect columns: rules v2 cut empty patches from 16 to 6 per run, the halved thinking budget cut timeouts from 10 to 2 and ran 8% faster, and dropping past reasoning was clearly harmful (timeouts 3 → 15, 19% slower). A larger call cap bought nothing measurable and costs runtime, which matters under the 12-hour limit.

## [36]
### 5.2 Failure taxonomy: which failures the changes touched

Each run ends in exactly one class: solved; session timeout; empty patch; wrong patch after hitting the call cap; wrong patch within budget. The paper's Figure 5 is reproduced below (`code/analysis/fig_failures.py`).

## [38]
Rules v2 and the halved thinking budget remove most empty patches and timeouts, but many of the freed runs end as wrong patches, which remain the largest failure class. Mechanical failures are cheap to fix with prompt and budget changes; wrong fixes are not.

## [39]
<a id="6"></a>
## 6. Context compaction and the reasoning re-send trade-off

The ADK harness summarises older events once the prompt passes **14,336 tokens** (`EventsCompactionConfig`, keeping 5 recent events). We counted compactions per run from per-step prompt-token traces: a sharp drop in prompt tokens between consecutive steps marks one.

## [41]
### 6.1 Is it just difficulty?

Hard tasks need more steps, so they compact more *and* fail more. To separate the two, we use a task-difficulty proxy that never sees the run itself: the task's solve rate over **all other** paired FreshSWE runs (leave-this-run-out). The paper's primary analysis is a logistic regression of *solved* on indicators for one and for two-or-more compactions, the logit of that difficulty, and agent fixed effects, over all 2,970 runs (10 runs × 297 tasks), with a task-cluster bootstrap. The released script `code/analysis/compaction_analysis.py` reproduces it exactly; the table first shows the same picture stratified by difficulty.

## [43]
Controlling for difficulty shrinks the association (0.29/0.10 → 0.50/0.39), so a large part of the raw gradient is task difficulty, but a clear association remains. Whatever remains is still only a **correlate of failure**: compaction is not proven to cause it, and the difficulty proxy is itself noisy.

### 6.2 The tempting fix: stop re-sending past reasoning

Decoding served prompts showed that with `include_thoughts: true` each earlier turn's full reasoning is re-sent in every later request. That is the main driver of context growth. The harness supports `include_thoughts: false`, which drops past thoughts from history while the model still thinks at every turn. We also tried halving the thinking budget (4,096 → 2,048 tokens) and keeping past thoughts.

## [45]
Dropping past reasoning **backfired**: without its earlier thoughts the model re-derives its plan at every turn, so runs got slower and session timeouts rose several-fold. Halving the thinking budget kept solves level and cut timeouts. Context growth is the price of continuity, and the right lever is *how much* the agent thinks per turn, not *whether* it remembers.

## [46]
<a id="62"></a>
### 6.2 A negative result: distilling stronger open-model trajectories into a small LoRA

The most replicated way to improve open coding agents is supervised fine-tuning on solved trajectories from a stronger teacher. We tried a small version within the competition's limits: solved Python trajectories from the CC BY 4.0 [nvidia/Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces) set, re-simulated into the competition harness's own tool format (observations regenerated by the harness code, prompt tokens identical to served requests on 120/120 checks), then a QLoRA (r = 32) on Gemma 4 31B.

| run | training trajectories | held-out teacher NLL | agent solved | reasoning per call | calls identical to the previous call |
|---|---|---|---|---|---|
| base agent | – | 0.886 | 37/60 (mean of 3 draws) | ~829 chars | ~5% |
| pilot, checkpoint at ~70 trajectories | ~70 | ~0.30 | 11/60 | ~130 chars | ~80% |
| pilot, final | 80 | 0.336 | 4/51 (stopped early) | ~130 chars | ~80% |
| v2: longer thoughts kept, long-reasoning trajectories only | 76 | – | 51/120 vs 53 and 53 for the base | – | 0/85 (4-pair smoke) |

**What went wrong.** Teacher NLL fell threefold while the agent collapsed: it copied the teacher's one-line thoughts ("Let me look at…"), stopped deliberating, and looped on near-identical shell calls until the 28-call budget ran out. Our converter had trimmed every teacher thought to 150 words, so the training set's median reasoning was 261 characters per step, against about 829 for the base model's own thinking. Keeping longer thoughts (v2) removed the loops, but in one 12-hour Kaggle session (4×L4, about 52 packed tokens/s) the run saw only 76 trajectories and the adapter ended within noise of the base, slightly below it.

**Two cheap checks that would have caught it** (both run in minutes on a handful of tasks, before any full evaluation):
1. **Reasoning length per call** against the base model's own. A large drop means the adapter is imitating style, not skill.
2. **Share of tool calls identical to the previous call.** Above ~20% means the agent is looping.

Teacher NLL is not a proxy for agent quality. The published gains from trajectory distillation use thousands of trajectories and full fine-tuning; a few dozen LoRA steps are not a small version of that result.

## [48]
<a id="7"></a>
## 7. Practical checklist for competitors

1. **Measure σ before you trust a delta.** Resubmit an identical bundle 2–3 times, or estimate it from local seed discordance with Eq. 2 (base-rate corrected). On this board σ ≈ 1–1.5 tasks.
2. **Compute the draws your decision needs (Eq. 3)** before spending slots. One task of difference needs 18–37 draws per arm; you have far fewer.
3. **Decide locally, on paired runs.** Same tasks, both arms, several seeds, a task bootstrap and a sign test. Pick final submissions by the mean over several draws, never by the luckiest one.
4. **Use fresh, repository-disjoint, terse-enough tasks.** Concrete or leaky statements inflate gains; stratify by statement type and leak flag (both labels are in this dataset).
5. **Count your looks.** Every check against a holdout makes it a little more of a training set.
6. **Watch context growth.** Most runs hit the 14,336-token compaction threshold. Prefer a smaller thinking budget and terse tool output over removing past reasoning.
7. **Keep a runtime margin.** Local projections of total scorer runtime were ≥1.36× optimistic for us; leave at least 1.4×.
8. **Check a distilled adapter's behaviour before its score.** Compare reasoning length per call with the base model and count repeated identical tool calls (Section 6.2); teacher NLL will not warn you.

## [49]
<a id="8"></a>
## 8. Build your own fresh tasks with the miner

The dataset ships the full miner (`code/mining/`). It is CPU-only but needs network access to clone repositories and fetch wheels, so the commands below are shown, not executed, on Kaggle.

## [51]
**Pipeline** (each stage is resumable; state lives per candidate):

```text
repos.py ─► clone ─► wheels (offline cp312 wheel set) ─► candidates (first-parent commits touching src + tests)
        ─► statement (linked issue or PR body) ─► verify: gold 2/2, empty 0/2, flaky screen
        ─► export (SWE-bench JSONL) ─► validate_export.py (static + dynamic checks)
```

```bash
# 1) list permissive repositories in code/mining/repos.py (licences are checked again on export)
# 2) mine and gate (needs git + network; run on any Linux box)
python3 code/mining/mine.py --stage all
# 3) validate the exported tasks
python3 code/mining/validate_export.py
# 4) label statements (concrete / terse / design) for stratified reporting
python3 code/scripts/statement_informativeness.py data/mined/tasks.jsonl
# 5) compare two agents on the same tasks
python3 code/analysis/paired_stats.py results
```

The gating rules (gold 2/2, empty 0/2, no flaky pass-set tests) are what make a mined task *sound*: a task the gold patch cannot reliably solve, or that an empty patch passes, only adds noise to every comparison.

## [52]
<a id="9"></a>
## 9. Citation, licence and acknowledgments

```bibtex
@misc{mobassir2026toosmall,
  title        = {Too Small to See: Resolution Limits, Leaky Statements and Re-sent Reasoning},
  author       = {Mobassir},
  organization = {Hiperdyne Corporation},
  year         = {2026},
  howpublished = {Kaggle Gemma 4 Developer Agent Paper Track writeup and companion dataset},
  url          = {https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/too-small-to-see-resolution-limits-leaky-stateme},
  note         = {Paper: https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/too-small-to-see-resolution-limits-leaky-stateme}
}
```

**Licence.** Our code, annotations and results: Apache-2.0. Each task points to an upstream repository under its own permissive licence (MIT, Apache-2.0 or BSD; see `LICENSE_AUDIT.csv`). The census-derived draws (`census_config_draws.csv`) come from Afshar's CC BY 4.0 census. FreshSWE-Py tasks are referenced by id only. Model weights and adapters are not included (Gemma Terms of Use).

**Acknowledgments.** Experiments were run on GPU servers provided by [Hiperdyne Corporation](https://hiperdyne.com/). We thank the authors of the public notebooks and census whose shared work made the noise measurement possible.

*If this notebook helped you reason about your own leaderboard results, an upvote helps others find it.*
