
## [cell 0]
# Gemma 4: Public Agent Ideas and Evidence

## Abstract

Public repair agents vary in their architecture, prompts, search, editing, verification and use of time. A catalogue of 187 public notebooks groups 74 source mechanisms into nine families and relates their presence to recorded public scores. A paired local screen compares four configurations on 31 tasks from four repositories absent from earlier project evaluations. The budget-fit single agent and the budget-aware prompt each resolve nine tasks; adding edit-fallback and file-shortlist tools resolves eight with either prompt. These results leave small quality differences unresolved, while measured task times approach the competition's twelve-hour allowance. This release submits the unchanged Budget-Fit agent by [Wilmer E. Henao / verracodeguacas](https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent), under Apache 2.0, and retains the budget-aware bundle as `budget_aware_variant.zip`. The choice follows [Dariush Afshar's repeated-run analysis](https://www.kaggle.com/code/dariushafshar/gemma-4-most-run-public-config-averages-10-58): Budget-Fit averages 10.0 of 58 public tasks over ten draws, compared with 8.7 for seven subsequent draws of the budget-aware v2 files.

## The repair task

Each task supplies an issue report and a Python repository snapshot. The agent inspects the source, edits it and produces a patch that is checked by hidden tests. The organizers describe **about 120 tasks**, split between public and private scoring, with a **twelve-hour total limit** that includes sandbox setup and excludes patch validation. Sequential processing makes the average task time consequential: 120 tasks allow 360 seconds each before shared overhead. This is planning arithmetic, rather than an observed hidden task count. Every agent in a bundle shares one base model; this release uses the official quantized 31-billion-parameter Gemma 4 model. [Official evaluation](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/evaluation), [data and harness](https://www.kaggle.com/competitions/gemma-4-developer-agent/data).


## [cell 3]
*Figure 1. The map summarizes source presence and recorded public score badges. Axes and colour show notebook counts and score fractions. Source: the [public catalogue and mechanism annotations](https://www.kaggle.com/datasets/dmitriigluzdov/gemma-4-serving-and-lora-verification-kit), observed 14 October 2026.*

## A map of public ideas

**Fact:** the snapshot contains 187 distinct notebook URLs, 49 observed score badges and 138 missing scores. It has no duplicate URLs. Seven licences remain unverified, and four output endpoints were unavailable; source inspection still covered all 187 notebooks. Missing scores stay missing. The catalogue covers the public listing captured on the observation date, not every future notebook or every historical revision.

The nine families describe different parts of a repair: architecture assigns roles; prompts organize decisions; localization finds relevant code; editing changes it; verification checks it; budgets limit work; sampling controls generation; model variants include model and serving investigations; adapters change weights. Counts below are distinct notebooks **mentioning a mechanism in that family**. They include source proposals, inherited declarations and explicit prohibitions. For example, graph tools appear in the budget-fit declaration even though its prompt prohibits their use; adapter text can discuss an option without shipping weights. The map therefore measures visible ideas, not tool execution.


## [cell 5]
**Fact:** a public score belongs to one notebook revision and one run. A notebook's best badge may refer to an older revision than the inspected source. The maximum score in a family is consequently an association, not the contribution of that mechanism. Forks share ideas and are not independent replications. Broad categories often inherit the same maximum from one notebook.

The budget-fit family is a useful concrete example. verracodeguacas supplies a compact single-agent configuration. Matterhorn3838's prompt emphasizes exact issue requirements and nearby implementation patterns. flexonafft adds bounded batches of independent searches, small caller and test views, reuse of discovered paths, and recovery from failed edits. The released budget-aware bundle preserves the budget-fit configuration and changes only its system prompt. These are credited prompt antecedents, rather than experimentally isolated steps. [Budget-fit source](https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent), [issue-focused prompt source](https://www.kaggle.com/code/matterhorn3838/gemma-4-superagent), [budget-aware source](https://www.kaggle.com/code/flexonafft/gemma-4-budget-aware-coding-agent-v2?scriptVersionId=357955943).


## [cell 7]
*Figure 2. Credited ancestry and recorded public score fractions. Scores were observed on the source pages, not reproduced as a three-step experiment. Source: the three public notebooks linked above and the [bundle attribution registry](https://www.kaggle.com/datasets/dmitriigluzdov/gemma-4-serving-and-lora-verification-kit).*

## What changes the score: measured comparisons

### Public runs

The public score is the share of solved tasks among **58 public tasks**, displayed truncated to two decimals, so one task moves it by about 0.017. The count of 58 is the only one between 30 and 130 that reproduces every displayed score, as shown in [Dariush Afshar's leaderboard analysis](https://www.kaggle.com/code/dariushafshar/gemma-4-lb-58-tasks-bronze-is-a-124-team-tie); the tables convert each score back into solved tasks. Modifications of the budget-fit reference and of the released bundle have one run each. Three sets of files have several runs.


## [cell 9]
**Fact:** identical files solved 4, 6 and 7 tasks for the [coder–analyzer archive](https://www.kaggle.com/code/romanrozen/gemma-eda-baseline-for-a-start-lb-top-1), 8 and 12 for the alternative-prompt archive, and 7, 7, 9, 11 and 13 for the released budget-aware files. Third-party values are reported by their authors: the [identical-file reproduction by jvnhonglei](https://www.kaggle.com/code/jvnhonglei/gemma-4-superagent-reproduction), the two runs in [Dariush Afshar's analysis](https://www.kaggle.com/code/dariushafshar/gemma-4-lb-58-tasks-bronze-is-a-124-team-tie) and the original author's 13. Dates and scorer conditions differ. The same analysis reports 8 to 11 solved tasks over seven runs of the budget-fit reference files, a mean of about 10. Single runs therefore differ by up to six tasks without any change in files, and modifications that move a score by one or two tasks cannot be ranked from single runs. The released bundle at temperature 0 (9 tasks) and 0.4 (7 tasks) stays inside the range of its identical draws.


## [cell 11]
*Figure 3. Public runs in solved tasks. Filled points are project runs, open points are third-party runs or the original author's result, and lines join identical files. Source: [dated observations](https://www.kaggle.com/datasets/dmitriigluzdov/gemma-4-task-soundness-and-local-results).*

### Paired local screen

**Fact:** all four configurations completed the same **31 tasks at seed 1**, giving 124 outcomes with no missing outcomes or duplicate task–configuration pairs. The repositories were pyairtable (7 tasks), django-axes (7), polyfactory (13) and bandit (4); none had appeared in the earlier project evaluations. Empty-patch controls resolved 0/31 and reference-patch controls resolved 31/31. This was a development screen used for comparison and selection. The second seed and separate model confirmation were not run.

All configurations retained the same model, sampling and eight-minute limit. A100 execution used one model replica and eight concurrent clients. Task times include agent work, setup/process overhead and teardown, while excluding grading and shared server startup. They are not measured sequential runtimes on the competition's four L4 GPUs. [Per-task measurements and frozen protocol](https://www.kaggle.com/datasets/dmitriigluzdov/gemma-4-task-soundness-and-local-results).


## [cell 14]
**Fact:** 11 of the 31 tasks were resolved by at least one configuration, six by all four and none of the remaining 20 by any. The totals differ only through five tasks: Budget-fit alone resolved two polyfactory tasks and missed one django-axes and one polyfactory task that the budget-aware prompt resolved. Each pairwise gap rests on one or two tasks at a single seed, so it is smaller than the run-to-run variation seen in repeated public draws of identical files.

## [cell 16]
*Figure 4. Resolution counts and measured time per task. The dashed line is a planning allowance, not a measured scorer threshold per task. Source: [the complete local screen](https://www.kaggle.com/datasets/dmitriigluzdov/gemma-4-task-soundness-and-local-results).*

**Fact:** the budget-aware prompt has two candidate-only wins and two reference-only wins. The tool configurations have one win versus two losses, and two wins versus three losses. Each exact two-sided sign test gives p = 1.0. These task-level tests ignore dependence within four repositories and multiple comparisons; p = 1 does not establish equivalence. Repository weighting can also change the descriptive ordering.

The arithmetic projection for 120 tasks is 11.63 hours for budget-fit, 11.99 for budget-aware, 12.46 for budget-fit with tools and 13.02 for budget-aware with tools. These values exclude shared startup and do not transfer directly to competition hardware. **Hypothesis:** time per task is the binding practical constraint for this family. A scorer-like sequential timing study would test that hypothesis. The current quality measurements do not resolve a prompt or tool advantage; their differences remain compatible with noise.

### Were the added tools used?


## [cell 18]
**Fact:** the file-shortlist tool was loaded on eight tasks with the budget-fit prompt. All eight first passed an incorrect repository root and then retried successfully, producing eight path failures and eight successful calls. The budget-aware configuration with added tools declared both but used neither. Edit fallback was never exercised. **Hypothesis:** the local path mismatch consumed useful budget; the screen cannot isolate its effect or establish that it would occur in the competition container. These outcomes therefore do not show that the unused edit-fallback mechanism is ineffective.

Agent session timeouts numbered 6, 6, 9 and 13 across the four configurations. One additional budget-aware run exhausted the call limit. Timeout recovery can still yield a patch that passes grading, so timeout and resolution are not mutually exclusive. Grading errors and grading timeouts were absent.

## The packaged agent

The primary output, `submission.zip`, is the unchanged **Budget-Fit agent by Wilmer E. Henao / verracodeguacas**, under [Apache 2.0](https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent). It locates the relevant source, makes a focused edit, runs a targeted check and finishes with a patch.

The release retains **eight minutes, 28 counted calls and 80 turns per task**, a 240-second command limit, temperature 0.2, top-p 0.95, an 8,192-token output cap and a 4,096-token thinking budget on the 31-billion-parameter model. The archive and all four source members remain byte-identical to Budget-Fit. The exact archive bytes are reproduced on CPU and the full SHA-256 is asserted, without model inference or runtime internet access.

The choice follows [Dariush Afshar's repeated-run analysis](https://www.kaggle.com/code/dariushafshar/gemma-4-most-run-public-config-averages-10-58): Budget-Fit averages 10.0 of 58 public tasks over ten draws, compared with 8.7 for seven subsequent draws of the budget-aware v2 files.

The earlier budget-aware bundle is retained unchanged as `budget_aware_variant.zip`. It combines the Budget-Fit configuration with **Igor Zharov / flexonafft's** prompt. [Budget-aware source and Apache 2.0 licence](https://www.kaggle.com/code/flexonafft/gemma-4-budget-aware-coding-agent-v2?scriptVersionId=357955943).

**Variations already measured for the budget-aware bundle:** temperature 0 and 0.4 gave 9 and 7 solved tasks, inside the range of identical draws, so 0.2 is retained. The 12-billion-parameter model with the same prompt, tools and limits exceeded the twelve-hour limit and received no score; the scorer does not report which tasks ran long. **Hypothesis:** the smaller model finishes fewer tasks early and more often runs to the eight-minute cap. A model change therefore needs a sequential timing check before submission. In a local comparison on 31 tasks with the same files, the 12B solved 3 or 4 tasks per run against 9 and 11 for the 31B, so the 31B model is kept. [Per-task comparison](https://www.kaggle.com/datasets/dmitriigluzdov/gemma-4-task-soundness-and-local-results)


## [cell 20]
### Archive check

The [kit's offline check](https://www.kaggle.com/datasets/dmitriigluzdov/gemma-4-serving-and-lora-verification-kit) reads the archive against the published harness rules: file name, one root configuration, accepted file types, a single permitted model, adapter structure and rank, token ceilings and the unpacked size. It also prints the time budget. The plan uses 116 tasks, 58 public and an equal private split, with the local mean of the released configuration and a 15-minute start-up allowance. The check reads only the archive; it cannot show that a run finishes in time.

## [cell 22]
**Fact:** the archive passes every structural rule. At the full eight-minute cap, 116 tasks would need about 15.7 hours, so the run fits twelve hours only when most tasks finish early. The local mean projects to about 11.5 hours with the start-up allowance. Local times come from a shared A100 server with eight concurrent clients and do not transfer exactly to the scorer's four L4 GPUs.

## [cell 23]
## Practical guidance and limitations

1. **Measure completion time before expanding the agent or changing the model.** An eight-minute cap does not imply twelve-hour completion across about 120 tasks. Shared startup, sandbox setup and long-tail tasks need a measured allowance; the released bundle on the 12-billion-parameter model exceeded the limit with the same cap.
2. **Test one mechanism on fixed tasks and seeds, and judge public scores by several runs.** Retain errors and timeouts, inspect paired wins and losses, and reserve new repositories for confirmation. The present screen is too small to settle modest effects, and identical files differ by up to six public tasks between runs.
3. **Check actual tool use and successful execution.** A declared tool cannot help if it is never called; a path error can consume the same budget as useful work. Trigger frequency, successful calls and repair quality answer different questions.
4. **Separate provenance from effectiveness.** Preserve the exact bundle and its licence. Public badges, source tags and author reports are useful evidence with different limits; none establishes private performance.
5. **Check the archive offline before submitting.** A wrong file name, a nested folder or a second model costs a daily submission; the offline check detects these cases without the competition packages.

The unchanged public prompt has limitations: its final paragraph suggests checking after patch submission, although the harness terminates the agent loop on submission. Its claims about protected tests and graph usefulness are prompt policies, not complete descriptions of the harness. Keeping the source unchanged preserves the observed reference; it does not endorse every instruction as optimal. Verification must precede the final patch action. [Official harness reference](https://www.kaggle.com/competitions/gemma-4-developer-agent/data).

The catalogue is a dated, heuristic source map. Best badges can refer to older source, unscored notebooks can contain useful ideas, and inherited boilerplate inflates some families. The screen has one seed and four repository clusters, with no independent model confirmation. Public scores span dates and scorer conditions; third-party runs are reported values. No hidden-performance estimate or unmeasured probability is supplied.

## Credits and references

The released configuration and prompt are **Apache 2.0**: **verracodeguacas** for the [budget-fit core](https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent), **Matterhorn3838** for the [issue-focused prompt antecedent](https://www.kaggle.com/code/matterhorn3838/gemma-4-superagent), and **Igor Zharov / flexonafft** for the [budget-aware prompt](https://www.kaggle.com/code/flexonafft/gemma-4-budget-aware-coding-agent-v2?scriptVersionId=357955943). The attribution chain also credits the [official starter by the competition organizers](https://www.kaggle.com/competitions/gemma-4-developer-agent/data). **Dariush Afshar** supplies the [leaderboard analysis](https://www.kaggle.com/code/dariushafshar/gemma-4-lb-58-tasks-bronze-is-a-124-team-tie) that establishes the 58-task public count and reports repeated runs of identical files; **jvnhonglei** supplies an [identical-file reproduction](https://www.kaggle.com/code/jvnhonglei/gemma-4-superagent-reproduction). **Roman Rozen** supplies the [coder–analyzer reference](https://www.kaggle.com/code/romanrozen/gemma-eda-baseline-for-a-start-lb-top-1), also Apache 2.0. The [Apache 2.0 licence](https://www.apache.org/licenses/LICENSE-2.0) and attribution notices accompany the public bundle.

**Dmitrii Gluzdov** supplies the local measurements, edit-fallback and file-shortlist tool experiments, catalogue annotations and the offline archive check. Original measurements and documentation are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); original code is Apache 2.0. Every mapped notebook is credited below by author, source link and observed licence. An unknown licence records missing evidence and grants no code reuse permission. No code from those sources is redistributed.

Data: [Task Soundness and Local Results](https://www.kaggle.com/datasets/dmitriigluzdov/gemma-4-task-soundness-and-local-results) and [Serving and LoRA Verification Kit](https://www.kaggle.com/datasets/dmitriigluzdov/gemma-4-serving-and-lora-verification-kit). Competition: [overview and evaluation](https://www.kaggle.com/competitions/gemma-4-developer-agent), [data and harness](https://www.kaggle.com/competitions/gemma-4-developer-agent/data). Related project study: [Task Soundness, Serving and Evaluation](https://www.kaggle.com/code/dmitriigluzdov/gemma-4-task-soundness-serving-and-evaluation).

