
## [0]
# Score your Gemma 4 agent on the 72 locally scorable tasks

A local score on all 129 published tasks mixes in 57 tasks whose result does not depend on your agent. This notebook
runs the competition harness on the other 72 and reports, task by task, whether your agent's patch passes the tests.

**Why 72.** On these 72 tasks the reference fix passes and an empty patch fails. On the other 57, the reference fix
itself fails in the local environment (54, mostly missing test packages) or an empty patch already passes (3). The
list comes from a reference-patch and empty-patch run of the harness on all 129 tasks; the per-task test output is in
the dataset [gemma4-agent-selftest-scorable-tasks-and-traces](https://www.kaggle.com/datasets/purnimapathak15/gemma4-agent-selftest-scorable-tasks-and-traces) (folder control/).

**How to use it**

1. Copy and Edit this notebook.
2. Add your submission folder as a dataset (agent.yaml at its root, as in submission.zip). Without one, the notebook
   scores the organizers' sample submission from the competition data.
3. Without a GPU, Save Version runs a CPU self-test: install, data, agent compile and budget check, then stops.
4. For a real score: accelerator GPU L4 x4, internet off, Save Version. At the competition budget (8 minutes, 28 tool
   calls per task) a 31B agent takes about 2 hours for the 72 tasks; E4B is faster.

**How to read this notebook**

| Cell | What it does | Needs a GPU |
|---|---|---|
| 1 | Checks the Python version and whether a GPU is attached | No |
| 2 | Installs the competition wheels and sets up offline model serving | No |
| 3 | Finds the competition data, your agent folder and the list of 72 tasks | No |
| 4 | CPU self-test: compiles your agent and checks its budget, without serving the model | No |
| 5 | Starts the model server (vLLM) for the model named in your agent.yaml | Yes |
| 6 | Runs the harness on the 72 tasks and writes diag_summary.csv | Yes |
| 7 | Per-task readout: tool calls by name, tool errors, the end of each transcript | Yes |
| 8 | Stops the model server | Yes |

Output: diag_summary.csv (one row per task: resolved, patch size, tool calls, seconds), the test output and patch of
every task in test_output/, and the harness traces. The last section lists what we measured with this setup.

A local rate on these 72 tasks is not the leaderboard score: the hidden tasks differ, and in our runs the leaderboard
score was 0.41 to 0.46 times the local rate (0.15 to 0.17 against 37 percent).

## [1]
**What:** environment check. **Why:** the competition wheels are built for Python 3.12 only, and the GPU decides whether this run is a CPU self-test or a real score.

## [3]
**What:** installs the competition wheelhouse and configures offline serving. **Why:** the scorer runs with internet off, so everything the harness needs must come from attached data.

## [5]
**What:** locates the competition data, every attached agent folder and the 72-task list. **Why:** if no folder with agent.yaml at its root is attached, the cell says so instead of scoring the wrong agent.

## [7]
**What:** the CPU self-test: compiles each agent with the harness's own compiler, checks that the model weights are attached and that all 72 tasks are present, and prints the budget. **Why:** an agent that fails to compile here would score 0.00 on the leaderboard; finding it costs no GPU time. Compare the printed budget with the largest that finished on the scorer in our entries: 8 minutes, 28 tool calls, 80 turns per task.

## [9]
**What:** serves the model with vLLM on the 4 L4 GPUs. **Why:** the harness talks to the model the same way the scorer does.

## [11]
**What:** runs every attached agent on the 72 tasks, one agent after the other in the same session. **Why:** agents compared in one session on the same tasks can be paired task by task (exact McNemar test).

## [13]
**What:** a per-task readout of tool use and errors. **Why:** a resolved count alone does not say whether a run failed at search, at the edit call or at the fix itself.

## [15]
**What:** stops the model server. **Why:** frees the GPUs at the end of the session.

## [17]
## What we measured with this setup

Every number below is public in the repository [gemma4-agent-track-blind-spots](https://github.com/pupa3066/gemma4-agent-track-blind-spots)
(branch main), with the file it comes from. Gemma 4 31B, official harness, competition budget unless stated.

| Comparison | Result | Test | Source |
|---|---|---|---|
| Reference fix and empty patch on all 129 published tasks | 72 scorable; reference fix fails on 54, empty patch passes on 3 | Control, no test | benchmark/harness_audit/gold_patch_control_129.csv |
| Official sample prompt (arm N) vs a grep over every Python file first (arm G), 72 scorable tasks | N 26, G 27 resolved of 72 | Not detected | README, Updates after the writeup (14 Nov) |
| Arm G (8 minutes, 28 tool calls per task) vs arm B (15 minutes, 50 tool calls), 72 scorable tasks | G 27, B 30 resolved of 72 | Exact McNemar p = 0.51, not detected | README (15 Nov) |
| Arm B on the leaderboard | No score: the run exceeded the 12-hour limit | Scorer message | README (15 Nov) |
| Leaderboard, hidden tasks, one draw per entry | N 0.17, L 0.17, G 0.15 | Within reported noise | README (13, 14 and 17 Nov) |
| Local rate vs leaderboard | 31B resolves 37 percent of the 72 locally; leaderboard 0.15 to 0.17 | Ratio 0.41 to 0.46, no test | README (14 Nov) |

Identical submissions can score differently on the leaderboard, so a difference of a few tasks between two entries
is not evidence on its own; a paired run of both agents in one session of this notebook is.

**Builds on.** The harness cells come from the organizers' getting-started notebook
(kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent). The scorable-task ceiling and the empty-patch
check were reported earlier on the forum (topics 743973, 756400 and 757661); this notebook packages that check as a
reusable scorer. The writeup behind this work, "What a Code Search Index Cannot See: Coverage, Chunk Length, Missing
Async Code" (Paper Track), and its code are in the repository linked above.
