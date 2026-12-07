
## [cell 0]
# Gemma and the Shape of Doubt

**Best measured public score: 0.18** (completed submissions 57111761 and 57329048; source: [`sub-hist-a/submissions.csv`](../sub-hist-a/submissions.csv)). This notebook explains the credited Gemma coding-agent bundle—its model, prompt, tools, sampling settings, and evaluation limits—and checks and rebuilds its deterministic four-file ZIP. It does not run Gemma inference or submit a score.

**Contents:** [Credits and provenance](#credits-and-provenance) · [Method](#method) · [Score mechanics](#score-mechanics) · [Scoring contract](#scoring-is-a-two-stage-contract) · [What we tested](#what-we-tested) · [Local uncertainty and correctness](#local-uncertainty-and-correctness) · [Budget and failures](#budget-and-failures) · [Public frontier](#public-frontier-how-the-top-public-bundles-differ) · [Leading notebooks](#what-the-five-leading-notebooks-add) · [Version comparison](#version-comparison) · [Measured score and next ideas](#measured-score-and-next-ideas)

## [cell 1]
## Credits and provenance

The reproduction base is Flexonafft's [Budget-Aware Coding Agent V10](https://www.kaggle.com/code/flexonafft/gemma-4-budget-aware-coding-agent-v2), licensed Apache-2.0. Its source credits Matterhorn3838's [Gemma 4 SuperAgent](https://www.kaggle.com/code/matterhorn3838/gemma-4-superagent); that attribution remains in the preserved prompt.

Hitarth Jain's [agent analysis](https://www.kaggle.com/code/hitarthjain0/gemma-4-agent-what-took-lb-0-12-0-24) informed the graph-tool discussion. Its scores are not attributed to this candidate. Other pulled notebooks were comparison references only; their license fields were unavailable, so no code is reused from them.

## [cell 2]
## Method

Four embedded text files define the agent, sampling settings, evaluation limits, and system prompt. The include loader resolves those files locally. Non-fatal checks report the model, tools, sampling, limits, and graph-tool prohibitions without stopping ZIP creation.

Fifteen figures are generated from the prompt, configuration, and embedded local result tables. Figures 1–4 explain design and instructions; Figures 5–7 show score mechanics; Figures 8–14 summarize local results, correctness, uncertainty, and development checks; Figure 15 compares public prompt lengths. Each figure reports the data or configuration shown; none predicts model behavior or a leaderboard score. The submission ZIP remains byte-identical to the credited Flexonafft V10 package.

The final cell writes a sorted four-file ZIP with fixed timestamps, then reopens it and compares every member with its source text. The submission logic is unchanged. No Gemma weights are loaded, no issue tasks run, and no submission is made.

## Run order

Run every cell from top to bottom with Python 3, PyYAML, and Matplotlib. Local execution validates the package and creates the ZIP; official model evaluation requires Kaggle's competition runtime.

**Start here:** 1. Run all cells. 2. Inspect the packaging checks. 3. Use the generated ZIP only in the authorized competition workflow.


## [cell 8]
**Figure 1 — Decorative header art.**

**Takeaway:** The artwork is decorative context and encodes no score or task outcome.

*Alt text: A question mark sits inside a frame beside three differently shaped tool nodes; the image is decorative.*

## [cell 10]
**Figure 2 — Configured task limits.**

**Takeaway:** The configured limits are 28 tool calls, 8 minutes, 240 seconds per command, and 80 turns; they are caps rather than observed usage.

*Alt text: Four labeled cards show caps of 28 tool calls, 8 minutes, 240 seconds, and 80 turns.*

## [cell 12]
**Figure 3 — Tool declarations and explicit bans.**

**Takeaway:** The bundle declares nine tools, while the prompt explicitly prohibits three graph tools; declaration alone does not show use.

*Alt text: Nine tool names are listed; three have a cross and the label Prompt prohibits, while six are labeled No explicit ban stated.*

## [cell 14]
**Figure 4 — A bounded call plan.**

**Takeaway:** The call plan reserves work through a 28-call ceiling and shares call 20 between its verification window and stop-exploring instruction.

*Alt text: A horizontal timeline spans calls 1 through 28. The prompt assigns calls 1–8 to locating and reading, 9–12 to editing, 13–20 to verification and correction, and call 20 onward to checking, fixing, and submitting. The boundary at call 20 is shared.*

## [cell 16]
## Score mechanics

The official harness gives each task a binary resolution result. Phase 1 produces a patch. A non-empty patch is applied to a fresh baseline in Phase 2, then the task's required tests run. A task resolves only when pytest exits successfully and the JUnit report validates with passing required tests and no failures, errors, or skipped required tests. The metric is:

`resolution rate = resolved tasks / tasks in the evaluation split`.


## [cell 17]
**Figure 5 — One-task score quantization.**

**Takeaway:** Under the recorded 58-task denominator and truncation rule, moving from 13 to 14 resolved tasks changes the displayed score from 0.22 to 0.24.

*Alt text: Two bars compare 13 of 58 tasks, displayed as 0.22, with 14 of 58 tasks, displayed as 0.24; an annotation marks one task as about 0.0172.*

## [cell 19]
**Figure 6 — Binomial planning band.**

**Takeaway:** The shaded bands are approximate planning intervals under independent Bernoulli outcomes, not measured run-to-run variance.

*Alt text: Shaded approximate 95% bands around the 13/58 and 14/58 mean rates narrow as independent draws increase; a second axis shows approximate two-sided test power.*

## [cell 21]
## Scoring is a two-stage contract

The official README is more specific than a generic “the tests passed” description: the patch is applied in a fresh verification container, and required JUnit test nodes must pass. A packaging pass is not a task resolution. An inference-server startup failure is also a different event from a model-generated patch that fails verification.


## [cell 22]
**Figure 7 — Official resolution path.**

**Takeaway:** A task counts as resolved only after a nonempty patch passes fresh-container verification and produces a valid passing JUnit report.

*Alt text: A non-empty patch flows through fresh-container verification and required tests; only a valid passing JUnit result becomes resolved equals one, then resolved tasks are divided by the evaluation-split size.*

## [cell 24]
## What we tested

| Experiment | Tasks/examples | Measured result | Exact fixture/task ID | Evidence receipt | What the result does not establish |
|---|---|---|---|---|---|
| Draft AA retrieval proxy | 1 supplied Requests task | Gold file in top eight: baseline 0/1, repo-map 1/1; separate E2B screen: both 0/1 | `requests_7427` retrieval fixture; `requests_6629` E2B task | AA preflight — local receipt `draft-aa/retrieval_metric.json` (campaign artifact; not attached to this Kaggle notebook); AA task receipt — local receipt `draft-aa/validation.json` (campaign artifact; not attached to this Kaggle notebook) | Model behavior or competition performance |
| Draft AD test-first prompt | 2 supplied Requests tasks | Base and variant each resolved 0/2 in the local E2B screen | `requests_6589`, `requests_6629` | AD local evaluation receipt — local receipt `draft-ad/local_evaluation.json` (campaign artifact; not attached to this Kaggle notebook) | 31B competition performance |
| Draft AF consensus prompt | No model tasks evaluated | Package/schema check passed; inference and task evaluation were not run | No task IDs (inference not run) | No model-run receipt | Any prompt or model effect |
| Draft AB temperature proxy | 1 paired task | Base 0.2 and candidate 0.05 each resolved 0/1; calls: 3 and 0; both outputs were empty patches | `requests_6629` | AB local evaluation receipt — local receipt `draft-ab/local-evaluation/report-20261027T094212152001Z-seed20261027.json` (campaign artifact; not attached to this Kaggle notebook) | An accuracy gain or official score |


- **Draft AA — retrieval proxy:** on one supplied Requests task, the gold file appeared in the selected top eight in 0/1 baseline examples and 1/1 repo-map examples. This measures deterministic retrieval, not model behavior. Its separate local E2B screen resolved 0/1 for both packages.
- **Draft AD — test-first prompt proxy:** the base and prompt variant each resolved 0/2 supplied Requests tasks in a local Gemma 4 E2B 4-bit screen. This does not measure competition 31B performance.
- **Draft AF — consensus prompt:** the package/schema check passed, but model inference and task evaluation were not run. Its model effect is unmeasured.
- **Draft AB — temperature proxy:** base temperature 0.2 and candidate 0.05 each resolved 0/1 task. The base used 3 tool calls; the candidate used 0. Both produced empty patches and stopped at the response-token limit. This sample shows no accuracy gain.

The retrieval, prompt, and temperature screens use different task counts and are not directly comparable. None supports an official score claim.

**Sources:** The reproduced base is Flexonafft's [Gemma 4 Budget-Aware Coding Agent v2](https://www.kaggle.com/code/flexonafft/gemma-4-budget-aware-coding-agent-v2), which credits Matterhorn3838's [Gemma 4 SuperAgent](https://www.kaggle.com/code/matterhorn3838/gemma-4-superagent). Draft AA also cites Hitarth Jain's [agent analysis](https://www.kaggle.com/code/hitarthjain0/gemma-4-agent-what-took-lb-0-12-0-24). Related prompt patterns are credited to [jvnhonglei](https://www.kaggle.com/code/jvnhonglei/gemma-4-superagent-reproduction), [evgendvorkin](https://www.kaggle.com/code/evgendvorkin/can-gemma-4-become-a-software-engineer), [verracodeguacas](https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent), [honghanhhh](https://www.kaggle.com/code/honghanhhh/gemma-4-baseline-lb-0-24), and [lynnsakurai](https://www.kaggle.com/code/lynnsakurai/gemma-4-budget-fit-agent-w-bounded-rescue). These are idea references; no source code or prose is copied into this evidence section.


## [cell 25]
**Figure 8 — Draft AA retrieval and local task outcomes.**

**Takeaway:** The one-task retrieval proxy favors repo-map for finding the gold file, while both separate one-task E2B checks resolve zero tasks.

*Alt text: Repo-map retrieval finds the gold file in one of one examples versus zero of one for filename-only ranking; the separate base and repo-map E2B run each resolve zero of one task.*

## [cell 27]
**Figure 9 — Draft AD test-first prompt.**

**Takeaway:** Neither the preserved base nor the test-first prompt resolves either task in this two-task local screen.

*Alt text: Both the preserved base and test-first prompt variant resolve zero of two tasks in this small local model screen.*

## [cell 29]
**Figure 10 — Draft AF consensus prompt status.**

**Takeaway:** The package/schema check passed, but this experiment measured neither inference nor task performance.

*Alt text: The local package/schema check passed; model inference, task evaluation, and an official score were not measured.*

## [cell 31]
**Figure 11 — Draft AB lower-temperature proxy.**

**Takeaway:** Lowering temperature from 0.2 to 0.05 did not resolve the paired task, and both variants returned empty patches.

*Alt text: Base and lower-temperature candidate each resolve zero of one task; the base used three calls, the candidate zero, and both stopped at the response-token limit.*

## [cell 33]
## Local uncertainty and correctness

This diagnostic uses the 12 unique public Requests tasks in the completed `fail-a` local run of the Flexonafft V10 package. The pinned local model was Gemma 4 E2B 4-bit; this proxy is not the competition's 31B evaluation. The V10 package hash matches the ZIP produced by this notebook's source candidate (`6ff73d104725cc31deadd18787f3f55e5ce534889cec82387e3b280637d34887`). The receipts record **1/12 tasks resolved**, with **9 model-request timeouts** and **2 tool-call-budget stops**. The same-byte result is reused here; this notebook update did not rerun inference.

The task receipts contain 0 confidence fields, and a review of the corresponding assistant transcript lines found 0 explicit confidence/uncertainty statements. Correctness is labeled for all 12 tasks by the named-test verifier, but confidence is not. A reliability diagram, ECE, or Brier score cannot be estimated from this evidence; Figure 13 shows the missing calibration input instead of inventing probabilities.

Sources: `fail-a/TAXONOMY.md`, `fail-a/validation.json`, and the four completed `fail-a/batch-*/harness-validation.json` receipts. All measurements are local proxy results, not leaderboard scores.

## [cell 34]
**Figure 12 — V10 local correctness and stop outcomes.**

**Takeaway:** The 12-task V10 proxy resolved one task; nine stopped on model-request timeouts and two on the tool-call budget.

*Alt text: One of twelve tasks resolved; nine stopped after model-request timeouts and two exhausted the tool-call budget.*

## [cell 36]
**Figure 13 — Confidence coverage versus verified correctness.**

**Takeaway:** The proxy recorded 12 correctness labels but no confidence scores, so it cannot support a calibration metric.

*Alt text: The verifier recorded twelve binary correctness labels, while the run recorded zero explicit confidence scores; calibration metrics are unavailable.*

## [cell 38]
## Budget and failures

The live bundle declares a 240-second command timeout, an 8-minute per-task cap, 28 tool calls, and 80 turns. These limits do not by themselves prove that a full run fits the competition-wide 12-hour ceiling. The Budget-Fit notebook gives its author-reported rationale: caps were selected from 129 local runs, and identical submissions reportedly varied by about two tasks on a 58-task public leaderboard. Treat those as source claims, not measurements from this draft.

The existing local V10 proxy receipt classifies 12 unique Requests tasks as 1 resolved, 9 model-request timeouts, and 2 tool-call-budget stops. Lucifer19 separately reports a GPU pilot that ran 738.1 seconds on four L4s, failed its 600-second inference-server health guard, and completed zero task pairs. That is an infrastructure-startup failure, not evidence of zero agent quality.


## [cell 39]
**Figure 14 — Local E2B development results.**

**Takeaway:** The small local E2B screen shows mixed outcomes across variants and is not evidence of Kaggle performance.

*Alt text: One of three distinct calibration tasks resolved; on two seeds for one shared primary task, V10 resolved zero, temperature 0.05 resolved two, and top-p 0.90 resolved zero. These are local MLX E2B proxy results, not Kaggle scores.*

## [cell 41]
## Public frontier: how the top public bundles differ

The comparison below describes the eight complete public `submission.zip` bundles in the local read-only pull snapshot, relative to Flexonafft's V10 reference. Every score shown is **self-reported in the author's kernel or notebook title; we did not measure it**. A missing claim means the title supplied no score. Where titles disagree, both claims are shown with their source. The model identifier is the same across all eight bundles; the declared tools, sampling, evaluation caps, and system-prompt lengths differ.

Authors are credited by Kaggle account name; each name links to the pulled notebook's Kaggle ref. Prompt lengths count characters in `prompts/system.md`. Sampling lists temperature (`T`), top-p (`p`), top-k (`k`; — means absent), and output-token cap (`out`). Evaluation caps are seconds, tool calls, minutes, and turns, in that order.

### Frontier snapshot and source manifest

**Collection snapshot: 2026-10-27.** `lastRunTime` is a single run-recency point only; it is not an update interval, cadence measure, or explanation of votes. The current read-only listing reported exact `lastRunTime` values for the alikalwar and cosmorin rows; the earlier same-day vote snapshot reported one for Flexonafft. For other refs, the current listing query returned no usable row, so the timestamp is marked unavailable rather than inferred.

The source archive did not record individual pull dates for these eight cached notebooks. The pull-date field therefore says `not recorded; present in 2026-10-27 local snapshot`. SHA-256 values identify the exact notebook bytes used in the comparison.

| Kaggle ref | Pull date | Source notebook SHA-256 |
|---|---|---|
| `alikalwar/gemma-4-agent-a-b-lean-submission-zip-builder` | Not recorded; 2026-10-27 local snapshot | `a0390f3946527fcac4a3a61ca1cae5324ec697911be14d117578811a0541c646` |
| `cosmorin/gemma-4-idris-v24-e07-faithful-replica` | Not recorded; 2026-10-27 local snapshot | `bcc12f7bfc36acf4af4072d37faafb52992f0d5e457055c2bea6d1e7dc0a7fbc` |
| `davis0178/gemma-4-agent-baseline` | Not recorded; 2026-10-27 local snapshot | `91b83d11f66a7e386173eee5d127efbbd1fdfbc006b5760bc89ce8ad8d9c53f6` |
| `flexonafft/gemma-4-budget-aware-coding-agent-v2` | Not recorded; 2026-10-27 local snapshot | `ec76bd9a4dedc4626bee9d31781469023e6cfe29b666afd095dff5723f717e7b` |
| `hitarthjain0/gemma-4-agent-what-took-lb-0-12-0-24` | Not recorded; 2026-10-27 local snapshot | `32c11ef211d7cbea367fa3af9f3a8542014f6441dfe219ca1480739ffca0dc20` |
| `hitarthjain0/gemma-4-apex-silver-agent-lb-0-24` | Not recorded; 2026-10-27 local snapshot | `15baaf20cafeb0e73f93a7d380cb98a49abbbc1d9d065eef9940a1422f68e051` |
| `honghanhhh/gemma-4-baseline-lb-0-24` | Not recorded; 2026-10-27 local snapshot | `17cb26fcc95ce9b587b7a7bf98a0321882c4f4deb0cfa7a02445a05740b5f60f` |
| `jasonxusk/gemma-4-fusion-repair-agent` | Not recorded; 2026-10-27 local snapshot | `84eae819043684a3a504ae2bb932fd3b94c32ad4fe13538c7c3bfa5d0a2f464d` |

### Local proxy receipts

These are small local checks. Their task counts and outcomes do not estimate general agent quality or leaderboard performance. Relative evidence links point to the repository receipts when this notebook is viewed with the source tree.

| Local check | Exact fixture/task IDs | Small-check label | Receipt |
|---|---|---|---|
| Draft AA retrieval and E2B screen | Retrieval fixture `requests_7427`; E2B task `requests_6629` | Retrieval: 1 fixture; E2B: 0/1 for each package | AA preflight validation — local receipt `draft-aa/retrieval_metric.json` (campaign artifact; not attached to this Kaggle notebook); AA task receipt — local receipt `draft-aa/validation.json` (campaign artifact; not attached to this Kaggle notebook) |
| Draft AB lower-temperature proxy | `requests_6629` | 1 paired local task; base 0.2 and candidate 0.05 both 0/1; 3 vs 0 calls; empty patches | AB run receipt — local receipt `draft-ab/local-evaluation/report-20261027T094212152001Z-seed20261027.json` (campaign artifact; not attached to this Kaggle notebook) |
| Draft AD test-first prompt | `requests_6589`, `requests_6629` | 2 paired local tasks; both variants 0/2 | AD local evaluation — local receipt `draft-ad/local_evaluation.json` (campaign artifact; not attached to this Kaggle notebook) |



## [cell 42]
## What the five leading notebooks add

Vote counts are a read-only CLI snapshot from **2026-10-27**; they do not show that any notebook feature caused votes. These notebooks add useful detail that the live V10 explainer did not foreground:

| Rank / votes | Notebook | Useful missing explanation |
|---:|---|---|
| 1 / 1,967 | [Getting Started — Ryan Holbrook](https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent) | GPU/runtime setup, offline wheel installation, server startup, then Phase 1 inference and Phase 2 verification. |
| 2 / 356 | [Budget-Aware Coding Agent v2 — Flexonafft](https://www.kaggle.com/code/flexonafft/gemma-4-budget-aware-coding-agent-v2) | Why its author chose a per-task budget and how the prompt turns that budget into an edit/check schedule. |
| 3 / 235 | [EDA Baseline — Roman Rozen](https://www.kaggle.com/code/romanrozen/gemma-eda-baseline-for-a-start-lb-top-1) | Task-data discovery, harness-grounded tool checks, issue/repository anatomy, patch safety, and a transparent baseline workflow. |
| 4 / 223 | [Budget-Fit Single Agent — Verracodeguacas](https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent) | Author-reported evidence behind the 4-to-8-minute / 40-to-28-call tradeoff and run-to-run leaderboard variation. |
| 5 / 141 | [Black Cat SWE Agent — Lucifer19](https://www.kaggle.com/code/lucifer19/black-cat-swe-agent-pack-instinct) | A concrete separation between packaging/compiler success and inference-service startup: its reported pilot timed out before any matched task pair ran. |

The pulled peer metadata did not expose license fields. This notebook credits each source and uses only short factual summaries; no peer code is redistributed.


## [cell 43]
## Version comparison

The current read-only output from the V2-titled Flexonafft notebook and the latest live V10 output have identical bytes and the same four members. That establishes equality for these two latest-run artifacts, not a historical Version 2-versus-Version 10 diff. Explicit CLI pulls for Flexonafft `/2` and `/10` each returned `403 Forbidden`, so this draft does not claim what changed between those numbered versions.

The current notebook source pull also omits the `FILES` assignment even though its latest run log records successful package checks. The exact current output archive is therefore the evidence used here; it hashes to `6ff73d104725cc31deadd18787f3f55e5ce534889cec82387e3b280637d34887`.


## [cell 44]
**Figure 15 — Prompt lengths in the 2026-10-27 public snapshot.**

**Takeaway:** The eight prompt lengths describe text size only; title score claims in this snapshot are unverified.

*Alt text: Eight prompts range from 1,006 to 6,985 characters; the bar color marks whether the notebook title states a score claim, and those claims are unverified.*

## [cell 46]
## Measured score and next ideas

The highest measured public score in this lane is **0.18**, for completed submissions 57111761 and 57329048 in [`sub-hist-a/submissions.csv`](../sub-hist-a/submissions.csv). The ZIP built here has SHA-256 `6ff73d104725cc31deadd18787f3f55e5ce534889cec82387e3b280637d34887`, matching completed submission 57237203 (V31), scored 0.17; the two 0.18 submissions have different historical bundle hashes that are not established by the retained receipts. This notebook rebuilds and verifies the package; its run is not a new competition score.

**What to try next:**

- Ask the agent to state uncertainty before each tool call.
- Compare bounded search strategies under the same model and limits.
- Test recovery from exact-match editing failures, one change at a time.

## [cell 47]
## Next

**What next:** Explore how the agent could make uncertainty explicit before each tool call, prioritize bounded searches and focused reads, and recover reliably from exact-match editing failures. Evaluate one idea at a time under the same model, sampling, tools, and task limits.

