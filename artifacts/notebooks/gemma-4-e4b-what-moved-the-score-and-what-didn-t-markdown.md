
## [0]
# Gemma 4 E4B small-model track: what moved the score and what did not

This is my progress write-up for the small-model bonus track (Gemma 4 E4B). I am not sharing code here, only what I tried, the scores I got, and what my local experiments showed. Updated 24 November 2026.

## Short version

I have scored six E4B runs on the leaderboard, including the untouched starter agent. All of them landed between 3 and 5 public tasks out of 58. My v7 files scored 0.08 the first time and 0.06 when I resubmitted them unchanged, so a one-task difference is noise, and none of my prompt changes has measurably helped.

The same harness on 31B scores roughly three times higher (0.20, then 0.17 on a resubmission). So I tried three times to distil 31B into E4B with a LoRA adapter. Every adapter made my agent worse on tasks I held out: it learned 31B's exploring, but not its ability to land a fix. I did not submit any of them.

Last, I tested whether a smaller thinking budget (1024 instead of 4096 tokens) helps E4B, on all 115 public fastapi and rich tasks. It did not: 10 solved against 11.

My final picks are v7 (E4B) for the small-model track and v8 (31B) for the main track.

## Setup

My agent is a single agent on gemma-4-e4b-it-qat-w4a16-ct with six tools: run_command, read_file, edit_file, write_file, get_status and submit_patch. I removed the graph tools and sub-agents and use no adapter. I give it 28 tool calls and 8 minutes per task, with a 4096-token thinking budget.

## My leaderboard scores

| Version | Model | What I changed | Public score | Tasks of 58 |
|---|---|---|---|---|
| v1 | E4B | Starter agent, model switched to E4B | 0.05 | 3 |
| v4 | E4B | My own step-by-step prompt, 40 tool calls and 4 minutes | 0.05 | 3 |
| v6 | E4B | Budget-Aware prompt and budgets, with a lean six-tool agent | 0.06 | 4 |
| v7 | E4B | v6 minus a stale prompt line about graph tools my agent does not have | 0.08 | 5 |
| v9 | E4B | v7 plus a verify-loop prompt edit | 0.05 | 3 |
| v7 again | E4B | I resubmitted the v7 files unchanged, to see the run-to-run spread | 0.06 | 4 |
| v8 | 31B | My v7 harness on the 31B model, as a reference | 0.20 | 12 |
| v8 again | 31B | I resubmitted the v8 files unchanged | 0.17 | 10 |

The public leaderboard is scored on about half of the hidden tasks. From the score steps I see, I estimate that is 58 tasks, so one task is worth about 0.017 on my score. Mobassir's notebook Why Your Leaderboard Can't See a 3-Point Gain measures the run-to-run noise in detail, and it matches what I saw: the same files re-scored move by one to two tasks.

## My local experiments (prompt and public adapter)

For a quick local test I used the 12 fastapi and rich tasks with the smallest reference patches, one task at a time.

| Experiment | Runs | Resolved | Mean seconds per task |
|---|---|---|---|
| My v7 harness, 3 repeats | 36 | 8 (2, 3, 3) | 72 |
| v7 plus a public pre-trained E4B LoRA adapter, 3 repeats | 36 | 7 (2, 3, 2) | 107 |
| My v9 verify-loop prompt, 1 pass | 12 | 2 | 102 |

The public adapter solved the same tasks as the plain model, one fewer overall, and ran about 48 percent slower, so I did not submit it.

## How my E4B agent fails

Across the 72 adapter-test runs I counted 57 failures. In 51 of them the agent produced a patch, the tests ran, and the tests failed. These runs usually ended after 7 to 20 tool calls and well under 3 minutes, and only a handful reached the 28-call cap. So on my harness the small model is not running out of time or tool calls. It submits a wrong fix early, with most of its budget unused.

In v9 I asked the agent to check its fix with a short Python check and keep correcting until the output matched. Locally it solved 2 of 12, the same as v7, and on the leaderboard it scored 3 tasks, so I dropped it.

## Distilling 31B into E4B

**Data.** I split the 115 public fastapi and rich tasks by a fixed hash: 86 for training, and 29 that I held out and never ran with 31B. I ran 31B on the training tasks with my exact v7 agent files (only the model name changed), up to six attempts each. I recorded every model request and response inside the evaluation process, so my training text is exactly what the served model sees, including the chat template and tool definitions. I checked that the recorded prompts re-tokenise to the same lengths the server reported, and they all did.

I kept 50 solved 31B runs, which gave me 997 model turns. I dropped the turns after the patch was submitted, and the turns whose file-tool call had failed.

One thing surprised me: even in its solved runs, 31B's edit_file calls failed 64 times out of 123, usually because the text to replace did not match the file exactly. The strong model also struggles with exact-match editing; it just recovers.

**Adapter 1.** I trained a LoRA with rank 16 and alpha 16 on the attention query and output layers and the MLP layers of the text decoder, using E4B weights decompressed from the served checkpoint. I put the loss on the model's own turns only. Kaggle's 4×L4 machines have no internet, so I wrote the adapter without extra libraries and saved it in the same format as a known-good E4B adapter. Long sequences ran out of memory, so I trained on sequences up to 8,192 tokens: 35 of my 99 recorded sequences (each used three times) plus 863 shorter 31B steps from the public verification kit. Training took 3.5 hours.

| Step | 0 | 30 | 60 | 90 | 120 |
|---|---|---|---|---|---|
| Validation loss | 0.488 | 0.378 | 0.354 | 0.348 | 0.347 |

I ran plain v7 and v7 with the adapter on the 29 held-out tasks, with the runs interleaved and everything else identical.

| 3 runs × 29 tasks | Plain E4B | E4B + adapter 1 |
|---|---|---|
| Solved per run | 1, 3, 2 | 1, 0, 2 |
| Solved in total | 6 of 87 | 3 of 87 |
| Hit the 28-call cap | 6 | 76 |
| Submitted no patch | 4 | 56 |
| Mean seconds per task | 190 | 281 |

The adapter changed my agent's behaviour, but in the wrong direction. Plain E4B submits early and wrong; with the adapter it explored until the budget ran out and usually never submitted. My guess was that the training text had too few submitting steps: most of it was single mid-run steps from the kit, and the length limit removed most of my long recorded runs.

**Adapter 2.** To fix that, I split every recorded run into windows that each start with the system prompt and the task, so the long runs and their final submit steps stay in. I weighted the submit step three times, lowered alpha to 8, and used little kit data. This run kept failing with GPU out-of-memory errors and never finished.

**Adapter 3.** I shortened the windows to 7,168 tokens, restored the run endings that the agent's own history shortening had cut, and made training stop cleanly on repeated out-of-memory errors. This one trained cleanly, with validation loss falling from 0.573 to 0.458 (on different data, so not comparable with adapter 1). The held-out test was stopped by Kaggle at about two hours, during the last adapter run, so I have three plain runs and two adapter runs.

| 29 held-out tasks | Plain E4B | E4B + adapter 3 |
|---|---|---|
| Runs | 3 | 2 |
| Solved per run | 2, 2, 3 | 1, 1 |

With adapter 3 the agent hit the 28-call cap in 19 and 21 of the 29 tasks, and submitted no patch in 17 of 29 in both runs. Keeping the submit steps did not change the outcome. The adapter still explores until the budget runs out and still lands fewer fixes than plain E4B. In both adapters that finished training, a lower validation loss did not give me more solved tasks.

Another team, Japan Open Data Lab, published a similar result in the discussion post *Withdrawing, and sharing everything we measured*: their 31B-to-E4B LoRA (supervised, then DPO) also lost to the plain base model, and they also saw it pick up the teacher's long, cautious exploring.

## Thinking budget: 4096 against 1024

The same Japan Open Data Lab post reported that a 4096-token thinking budget hurt E4B on their harness and that 768 to 1024 worked better. That was the one cheap change left, so I tested it on my harness. I ran my v7 files on all 115 public fastapi and rich tasks, once with a 4096 budget and once with 1024, and changed nothing else (same prompt, 28 calls, 8 minutes, and an 8,192-token output cap). Because this does not train on anything, I could use all 115 tasks. I split them into two halves and alternated which budget ran first.

| 115 tasks | Thinking 4096 (v7) | Thinking 1024 |
|---|---|---|
| Solved, half 1 / half 2 | 7 / 4 | 5 / 5 |
| Solved in total | 11 | 10 |
| Ran into the 8-minute limit | 5 | 4 |
| Submitted no patch | 8 | 12 |
| Mean seconds per task | 181 | 172 |

Seven tasks were solved by both budgets, three only by 1024, and four only by 4096, so the net difference is one task in favour of 4096. That is well inside the noise. The smaller budget was only about 5 percent faster and left more runs without a patch. On my harness, thinking time is not what limits E4B, so I kept 4096.

## What I have learned

Starting from a proven public prompt was reasonable, but none of my changes since (prompt edits, a public adapter, distilled adapters, a smaller thinking budget) has produced a gain that stands out from noise.

A single leaderboard score says little. Identical files moved by one task on E4B and by two on 31B. I now compare versions by repeated local runs, on tasks I held out from any tuning.

Imitation loss is not task success. Both adapters that finished training matched the teacher's steps better and still did worse at the one step that matters, landing a correct fix.

Recording requests inside the evaluation process was a cheap way to get training text that matches the served template exactly. I would do it again before any LoRA work.

## Final picks

I am keeping v7 (E4B, 0.08 and 0.06) for the small-model track and v8 (31B, 0.20 and 0.17) for the main track. I am not making more changes to the agent before the deadline.

## Credits

My prompt and budgets build on the notebook Gemma 4 | Budget - Aware Coding Agent v2 by Igor Zharov (Apache 2.0). The public adapter, the extra 31B steps and the record format come from the dataset Gemma 4 Serving and LoRA Verification Kit by Dmitrii Gluzdov (CC BY 4.0). The thinking-budget idea came from Japan Open Data Lab's discussion post. Thanks to all of them for sharing their work. I used Claude to help run and analyse the experiments.

