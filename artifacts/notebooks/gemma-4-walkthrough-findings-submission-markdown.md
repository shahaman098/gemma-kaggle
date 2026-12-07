
## [cell 0]
# <p style="font-family:JetBrains Mono; font-weight:bold; letter-spacing: 2px; color:#005B46; font-size:140%; text-align:left;padding: 0px; border-bottom: 3px solid #003300">What the forum found since the last version</p>

*Updated 2026-10-15: this version builds a new agent, version 4, with thinking on (see* Version 4: thinking on*), and runs on wheelhouse 31.* Findings from the forum and public notebooks since my last update, with credit to the people who measured them:

- **Thinking on more than doubles the solve rate.** In a [129-task study](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746250), thinking off resolved 23 tasks against 48-51 with thinking on. Thinking budgets of 2,048, 4,096 and 6,144 resolved 50, 48 and 48, and temperatures 0.4 and 1.0 tied for best at 51. Every agent this notebook built before version 4 ran with thinking off.
- **`include_thoughts: false` no longer turns thinking off.** Since wheelhouse 29 (`adk_submission` 0.2.13), a thinking budget or level decides first, and the organizer constraints merge a default `thinking_budget: 4096` into every agent. A config with only `include_thoughts: false` now thinks with a 4,096-token budget; only `thinking_budget: 0` turns thinking off.
- **Per-task caps between about 5 and 9 Kaggle minutes measure flat.** In a follow-up, the same author calibrated their GPUs against Kaggle's 4x L4 (Kaggle is about 1.25 times slower per token) and found no detectable difference between 4, 4.5 and 7 local minutes. Their 5.5-minute Kaggle submission completed within the 12 hours.
- **The leaderboard is noisy.** In [Measure Before You Tune](https://www.kaggle.com/code/dmitriigluzdov/gemma-4-measure-before-you-tune), dmitriigluzdov scored one byte-identical archive at 0.12, 0.10 and 0.06, and two repeats of one configuration in the 129-task study differed by 7 tasks. A gap of a few hundredths between two submissions says little.
- **The public recipe has converged.** [Budget-Fit Single Agent](https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent) by verracodeguacas (0.18) and [the LB 0.24 baseline](https://www.kaggle.com/code/honghanhhh/gemma-4-baseline-lb-0-24) by honghanhhh share one agent, thinking 4,096, 8 minutes, 28 tool calls and a 240 s command timeout; they differ in the tool set and the prompt.
- **A LoRA adapter on the model's own traces has not helped yet.** In Measure Before You Tune, an adapter trained on resolved traces lowered held-out loss but resolved 2 of 32 runs against 4 of 32 for the base model.
- **The harness got more forgiving (wheelhouses 29-31).** An error no longer discards the patch, an unknown tool name comes back as a tool error, graph lookups accept short names, and edits to tests and test configs are stripped from every patch. Wheelhouse 31 gives the scoring pytest run its own `verification_timeout_seconds` (default 300 s). `validate_single_declared_model` is gone, so the check in the hosts' getting-started notebook fails; this notebook's check cell uses `adk_submission.discovery.discover_declared_models` instead.
- **Smaller models are allowed.** Since 2026-10-12 the hosts allow `gemma-4-12b-it-qat-w4a16-ct`, `gemma-4-e4b-it-qat-w4a16-ct` and `gemma-4-e2b-it-qat-w4a16-ct` besides the 31B, one variant for every agent in a submission, and each agent may attach its own LoRA adapter. To serve the 12B locally, vLLM needs the `--hf-overrides` arguments from the hosts' getting-started notebook.
- **Queue delays.** Submissions that waited more than 15 hours for a machine were marked "Kaggle Error"; the hosts lengthened the allowance and re-scored the affected runs. The time from submitting to a score includes this queue.

From the 2026-09-30 version, still true:

- **Every hidden task is solvable.** Ryan Holbrook (Kaggle staff) [confirmed](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744370) that the hidden tasks validate at 100% with their gold patches.
- **LoRA adapters were silently wiped before wheelhouse 23** ([report by Whisper Last](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743508)), and any adapter shrinks the KV cache from about 46,000 to about 7,600 tokens on 4x L4 ([measurements](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744331)).
- **Thoughts between tool calls:** ADK sends the previous thought as `reasoning_content`, but vLLM 0.19.1 only reads `reasoning` ([report](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744354)).
- **One public task is worth about 0.017**, since the public leaderboard covers about half of the ~120 hidden tasks.

If I missed a finding that belongs here, please point me to it in the comments.


## [cell 1]
# <p style="font-family:JetBrains Mono; font-weight:bold; letter-spacing: 2px; color:#005B46; font-size:140%; text-align:left;padding: 0px; border-bottom: 3px solid #003300"> Introduction</p>

## [cell 2]
This notebook explains what the competition actually runs, looks at the data and the starter kit, fixes three problems in the starter kit, and builds my own agent into a `submission.zip`.

Worth knowing up front:

- The unmodified starter kit (`sample_submission/`) **errored** when I submitted it: *"Your notebook hit an unhandled error while rerunning your code"*.
- Its `eval_config.yaml` caps every task at **1 minute and 10 tool calls**.
- Its two LoRA adapters are **no-ops**: every `lora_B` weight is zero.
- With those fixed and 5 minutes per task, it runs but scores **0.00**, so this notebook builds my own agent (see *Version 2: my own agent*).
- My agent's version 2 scored **0.10**. Version 3 adds memory handling and fixes found in the now-public harness code; its first submission ran past the **12-hour limit**, so it now caps each task at 4 minutes (see *Version 3: memory and robustness*).
- Version 4, which this notebook now builds, is one agent with **thinking on**, temperature 1.0 and 7 minutes per task, following the forum's measurements (see *Version 4: thinking on*).
- The platform allows **1 submission per day**.
- The official harness is public: the [wheelhouse dataset](https://www.kaggle.com/datasets/metric/gemma-4-developer-agent-wheelhouse), attached to this notebook, and the hosts' [getting-started notebook](https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent).
- Until the hosts re-uploaded the data on 2026-09-25, half of the graph and embedding files were **empty**, even on Kaggle; only the readable commit-named files remain now.
- The code graphs contain **no async functions**, and embedding similarity is a weak signal.

## [cell 3]
## <p style="font-family:JetBrains Mono; font-weight:bold; letter-spacing: 2px; color:#005B46; font-size:140%; text-align:left;padding: 0px; border-bottom: 3px solid #003300">Useful submit & scoring info</p>

- You submit a zip holding a **declarative Google ADK agent**: YAML configs, Markdown prompts, and optionally LoRA adapters and skills. There is no Python entry point.
- Kaggle's harness compiles it, serves the Gemma 4 model you declare with vLLM on **4x NVIDIA L4** (32k context), and runs the agent on about **120 hidden tasks from private repositories**.
- Each task runs in two phases:
  1. **Agent phase.** The agent works in `/workspace` (the repo at the task's base commit, offline) with 9 tools: `run_command`, `read_file`, `edit_file`, `write_file`, `get_status`, `submit_patch`, `search_similar_code`, `get_code_neighbors`, `get_code_subgraph`. Its patch is the `git diff HEAD` of the working tree.
  2. **Verification phase.** A fresh container applies the patch and the task's hidden tests. The task passes if pytest exits with code 0.
- The score is the share of tasks that pass.
- Limits: **12 hours for all tasks**, including sandbox setup; per-task limits in `eval_config.yaml`; under 3 GiB unpacked; one model for every agent: `gemma-4-31b-it-qat-w4a16-ct`, or since 2026-10-12 the 12B, E4B or E2B variant.

The harness libraries (`swegemma`, `adk-submission`, `adk-eval-core`) were published on 2026-09-25 in the [wheelhouse dataset](https://www.kaggle.com/datasets/metric/gemma-4-developer-agent-wheelhouse), and the hosts' [getting-started notebook](https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent) runs the real evaluator on the competition's 4x L4 machine. Tasks run one after another, and a run that passes 12 hours currently errors.

## [cell 5]
## <p style="font-family:JetBrains Mono; font-weight:bold; letter-spacing: 2px; color:#005B46; font-size:140%; text-align:left;padding: 0px; border-bottom: 3px solid #003300">The data at a glance</p>

## [cell 9]
Things to notice:

- Problem statements can be pull-request descriptions rather than issue reports, checklist and all, like the one above.
- 129 training tasks from 4 public repos. The hidden test set comes from private repos, so the score measures how well the agent generalizes, not how well it knows fastapi.
- `hints_text` is empty for every task.
- `patch` (the reference fix) and `test_patch` (the verification tests) are there for training and local checks. Every patch in `tasks.jsonl` lacks its final newline; add one before applying it with `git apply` or `patch`.
- `snapshots/<instance_id>.tgz` is the repo at the base commit. `graphs/` and `embeddings/` back the three code-intelligence tools (see the graph-tools section).

## [cell 10]
## <p style="font-family:JetBrains Mono; font-weight:bold; letter-spacing: 2px; color:#005B46; font-size:140%; text-align:left;padding: 0px; border-bottom: 3px solid #003300"> The starter kit, file by file </p>

## [cell 13]
- `agent.yaml` is the root agent: the model alias (`gemma-4-31b-it-qat-w4a16-ct`, Gemma 4 31B with 4-bit weights), a LoRA adapter, the system prompt (`!include prompts/system.md`), all 9 tools, and a sub-agent exposed as a tool.
- `sub_agents/code_analyzer.yaml` is a read-only analyzer. Wrapping it in `agent_tool` with `skip_summarization: true` keeps its file reads out of the root agent's context window.
- `configs/sampling.yaml` sets temperature 0.2 and thinking with a 4,096-token budget.
- `eval_config.yaml` sets the per-task budget.

## [cell 14]
## <p style="font-family:JetBrains Mono; font-weight:bold; letter-spacing: 2px; color:#005B46; font-size:140%; text-align:left;padding: 0px; border-bottom: 3px solid #003300">Three fixes before submission </p>

### The LoRA adapters do nothing

A LoRA adapter adds `B @ A` to a weight matrix, so if every value in `B` is zero, the adapter changes nothing. A safetensors file is an 8-byte header length, a JSON header, then raw tensor bytes, so we can check without extra libraries.

## [cell 16]
Every `lora_B` is zero, so both adapters are placeholders (rank 4, layer 0 only, byte-identical to each other). Dropping them and their `adapter:` lines leaves the model's behaviour unchanged and removes one thing that can fail at scoring time.

### The 1-minute budget

The sample `eval_config.yaml` gives each task 1 minute and 10 tool calls. The scorer allows 12 hours for all tasks, including sandbox setup.

## [cell 18]
How many tasks the scorer runs at once is not documented. My first version gave each task 5 minutes (with `timeout_seconds: 300` and `max_tool_calls: 50`) and scored **0.00**, and the whole run finished in about 80 minutes, far inside the 12 hours. The two public notebooks that scored above 0 ship no `eval_config.yaml` at all, so version 2 drops the file and runs on the harness defaults (the README lists 60 minutes per task). The sample's own comment says the file controls "per-task execution budgets and sandbox command timeouts", so `timeout_seconds` is most likely the per-command timeout.

Update: the hosts have since confirmed that tasks run one after another, and my version 3 submission, with up to 12 minutes per task, failed with *Notebook Exceeded Allowed Compute*. The 6 minutes above also has to cover model startup, task setup and the tests, so version 3 now caps each task at 4 minutes and 80 model calls (see *Version 3: memory and robustness*).

## [cell 19]
### Package files only, with `agent.yaml` at the root

The harness wants exactly one root config (`agent.yaml`, `agent.yml`, `root_agent.yaml` or `root_agent.yml`) at the root of the archive, only `.yaml`, `.yml`, `.md`, `.txt`, `.py`, `.json` and `.safetensors` files, and under 3 GiB unpacked. The zip built at the end of this notebook holds files only, with no directory entries.

Why change all three at once: my unmodified starter-kit submission errored, and the public notebooks that ran without errors at the time shipped no adapters, no `eval_config.yaml`, and files-only zips. Changing all three worked (the next run scored 0.00 without errors), but it does not say which change mattered.

## [cell 20]
## <p style="font-family:JetBrains Mono; font-weight:bold; letter-spacing: 2px; color:#005B46; font-size:140%; text-align:left;padding: 0px; border-bottom: 3px solid #003300">Graph tools: what they can and cannot do </p>

`get_code_neighbors(node)` and `get_code_subgraph(nodes)` query `graphs/<task>.json`; `search_similar_code(query)` ranks nodes by cosine similarity using `embeddings/<task>.npz`. The harness only offers these tools when both files are over 100 bytes.

The files are named `<repo>_<base_commit>`, the name the harness looks up. Until the 2026-09-25 re-upload the data also shipped task-named copies, half of them empty; the helper below finds a readable file either way.

## [cell 24]
- The only edge type is `calls`: no import or containment edges, and no module nodes.
- `get_code_neighbors` filters `edge_type` by exact match, and the data only has lowercase `calls`, so the docstring's `CALLS` returns nothing.
- Async functions and methods are missing entirely (first reported on the forum by Jason Wold https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/742911). Much of fastapi's request path is async, so the graph tools cannot reach it, while `grep` and `read_file` can.
- `search_similar_code` takes a symbol name, not a sentence. Offline, the query is matched to an existing node, then ranked by cosine similarity.
- The embeddings are dominated by one direction, so even random pairs of nodes score high, and top matches can be unrelated code. Treat the tool as a weak hint.
- Each `search_similar_code` result includes the node's full source with no length cap, and single nodes run past 100,000 characters (printed above). Here the harness's own function returns about 136,000 characters for the query `FastAPI` and 259,000 for `get_openapi`, more than the model's whole 32,768-token context. That overflow is an uncaught error, so the task's patch is lost.

## [cell 25]
## <p style="font-family:JetBrains Mono; font-weight:bold; letter-spacing: 2px; color:#005B46; font-size:140%; text-align:left;padding: 0px; border-bottom: 3px solid #003300">Version 2: my own agent</p>

## [cell 26]
Results so far on the public leaderboard (about 60 tasks):

| Submission | Public score |
| :--- | :--- |
| Starter kit, unmodified | error |
| Starter kit with the three fixes, 5 minutes per task | 0.00 |
| Version 2 of my agent | 0.10 |
| Version 3 of my agent, up to 12 minutes per task | error: *Notebook Exceeded Allowed Compute* (over the 12-hour limit) |
| [Black Cat SWE Agent](https://www.kaggle.com/code/lucifer19/black-cat-swe-agent-second-strike) by lucifer19 | 0.06 |
| [GEMMA: EDA, Baseline for a start](https://www.kaggle.com/code/romanrozen/gemma-eda-baseline-for-a-start-lb-top-1) by romanrozen | 0.12 |

Version 2 changes several things at once, based on what the two scoring notebooks have in common:

| Change | Why |
| :--- | :--- |
| No `eval_config.yaml`, so default budgets | Both scoring notebooks ship none; my 5-minute run scored 0.00 |
| Thoughts not returned (`include_thoughts: false`), output capped at 8,192 tokens | Shared by both scoring notebooks |
| A coder plus a read-only `code_analyzer` sub-agent that answers in a fixed format | The design of the 0.12 notebook, and the answer format follows romanrozen's; unlike that notebook, the coder keeps all nine tools, as in the starter kit |
| New prompts | The usual loop (reproduce, `py_compile`, targeted tests, `git diff` review), plus facts from this notebook: use `git grep` because the sandbox has no `rg` or `tree`, the working tree is graded even without `submit_patch()`, and the graph tools cannot see async code. The rules for pre-existing test failures are adapted from the starter kit's prompt |

Because several things change at once, a score will not say which change mattered.

## [cell 28]
## <p style="font-family:JetBrains Mono; font-weight:bold; letter-spacing: 2px; color:#005B46; font-size:140%; text-align:left;padding: 0px; border-bottom: 3px solid #003300">Version 3: memory and robustness</p>

## [cell 29]
What the released harness code shows (swegemma 0.2.7, adk_submission 0.2.11, google-adk 1.36.1):

- `run_command` keeps only the **first** 5,000 characters of output, but pytest prints its verdict at the end.
- When the conversation is compacted, older tool calls and tool outputs are dropped; only the model's own text is kept, and the original task message is summarized too.
- vLLM rejects a prompt longer than 32,768 minus `max_output_tokens`, and that error, like any uncaught error, discards the task's patch even after `submit_patch()`.
- `include_thoughts: false` turns thinking off entirely; `thinking_budget` and `seed` are never sent to vLLM. (This changed in wheelhouse 29: see the top section.)
- The file tools reject paths outside /workspace, so `write_file` to `/tmp/repro.py` fails.
- `skip_summarization: true` ends the coder's turn after every analyzer call, which triggers a harness nudge.
- `search_similar_code` returns full function and class bodies with no cap (see the graph-tools section).

Version 3 keeps the model, the tools and the coder-plus-analyzer design, and changes:

| Change | Why |
| :--- | :--- |
| The issue text is repeated at the end of both agents' instructions (`{problem_description}`) | Instructions are resent every turn, so the issue survives compaction |
| Long outputs go to a file in /tmp; the agent reads the end first with `tail`, then pulls more with `grep` or `sed` | Output is cut to its start, and pytest's verdict is at the end |
| The agent writes each important finding as a short note | Compaction keeps text, not tool outputs |
| Scratch files are created with `run_command` | The file tools cannot write to /tmp |
| Same error twice: change method, e.g. `sed -n` when `read_file` fails | Avoids retry loops |
| `skip_summarization: false`, and the coder sends the analyzer a one-line request | No forced turn break; the analyzer already has the issue |
| `max_output_tokens` 4,096, thinking still off | About 28,700 tokens of room for the prompt instead of 24,600 |
| Both agents are told never to call `search_similar_code`; the tool stays registered | One call can overflow the context and lose the patch; the harness's task message still mentions the tool, and calling a tool the agent lacks is also an error |
| `eval_config.yaml` with `max_time_minutes: 4`, `max_turns: 80` and `timeout_seconds: 120` | Tasks run one after another and the whole run must finish within 12 hours, so the average task has to stay under about 5.5 minutes, setup and tests included; my first version 3 submission, with up to 12 minutes per task, failed with *Notebook Exceeded Allowed Compute*. At the time and turn limits the harness still grades the working tree, so a cap only ends that one task, and `max_turns` also stops a model that keeps repeating the same call. `timeout_seconds` bounds each command and the verification tests; 120 seconds covered every test run in my local checks |

Several things change at once again, so a score will not say which change mattered.

## [cell 31]
## <p style="font-family:JetBrains Mono; font-weight:bold; letter-spacing: 2px; color:#005B46; font-size:140%; text-align:left;padding: 0px; border-bottom: 3px solid #003300">Version 4: thinking on</p>

## [cell 32]
When I submitted it, version 3 ran with thinking off, like every scoring notebook at the time. The 129-task study in the top section measured thinking as the largest single effect, so version 4 starts over from one agent with thinking on:

| Change | Why |
| :--- | :--- |
| One agent, no analyzer sub-agent | The analyzer did not help in the 129-task study (51 against 50 resolved), and in Measure Before You Tune a fast single agent tied a coder plus analyzer on a held-out repository at 43% less time per task |
| Thinking on: `include_thoughts: true`, `thinking_budget: 4096`, `max_output_tokens: 8192` | Thinking off resolved 23 of 129 against 48-51 with it on; 4,096 is the organizer default, and output room above the budget keeps a long thought from cutting off the tool call |
| Temperature 1.0, top_p 0.95, top_k 64 | 0.4 and 1.0 tied for best in the study; top_k 64 is Gemma's shipped sampling |
| The prompt asks for `run_command` and `submit_patch` only, while all nine tools stay registered | Fewer tools to choose from (my guess, not measured); the graph tools showed no benefit in the study, and the harness's task message still lists all nine |
| Call pacing: a source edit by the 10th tool call, no new exploration after the 16th, `submit_patch()` by the 20th, and submit as soon as one targeted check passes | Adapted from the call-based pacing in the Budget-Fit notebook; all tasks share the 12 hours |
| `eval_config.yaml`: 7 minutes, 28 tool calls, 240 s command timeout, 80 turns | The public recipe uses 8 minutes and 28 calls; 7 minutes leaves more margin under 12 hours, and caps between about 5 and 9 minutes measured flat |
| Scratch files only in /tmp, and never touch tests or packaging files | New files under /workspace become part of the patch, and the hidden tests are applied on top of it |

Version 3's files stay above for reference. The build below packages version 4.

## [cell 34]
## <p style="font-family:JetBrains Mono; font-weight:bold; letter-spacing: 2px; color:#005B46; font-size:140%; text-align:left;padding: 0px; border-bottom: 3px solid #003300"> Build, validate, and submit </p>

## [cell 39]
### What to try next

- The prompt: version 4's call pacing against the contract-first prompt of the 0.24 notebook, measured on enough tasks to beat the leaderboard's noise.
- Using the time that fast tasks leave unused, since all tasks share one 12-hour budget.
- When to use the graph tools versus `grep` and `read_file`, given the gaps in the graph-tools section.

If you have any ideas, please share in the comments.
