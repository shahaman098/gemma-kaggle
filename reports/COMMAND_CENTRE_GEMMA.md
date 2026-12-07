# Command Centre — Gemma 4 Developer Agent (Kaggle)

Adapted from the Universal Hackathon Command Centre. In this competition the judge is
not a human panel; it is a hidden pytest suite. Novelty scores nothing. Resolved tasks
are the only currency.

## 1. Competition decode

| Dimension | Reality |
| --- | --- |
| Theme | Offline autonomous Python repair with one open Gemma 4 model |
| Judge | Hidden tests, SWE-bench style; private split of ~60 tasks |
| Tracks | Main ($65k) and Small Model bonus ($10k, E2B/E4B final) |
| Constraints | 32k context, 12 h total, 1 submission/day, 2 finals, declarative YAML |
| Sponsor goal | Show Gemma 4 can drive a useful local coding agent |
| Generic/overdone | Budget-Fit prompt clones, graph-tool tourism, multi-agent theatre, LoRA distillation |
| What wins | More resolved tasks on unseen private repos, within the time limit |
| What is rejected | Toy demos, thin wrappers, anything that cannot finish 120 tasks |

What impresses in 60 seconds: a paired local result showing more resolved tasks on the
same tasks, not a UI. The wow moment is a diff that passes tests on a task the baseline
missed.

## 2. Winning patterns (measured here)

- Public top 0.24 is best-of-n: a 0.15 bundle resubmitted unchanged scored 0.24; 0.29 was
  an exploit Kaggle patched.
- Local 72-task: N (official sample prompt, 8 min/28 calls) = 28; V2 check-every-edit = 28
  (4 vs 4, p=1.0); our 5-min bundle = 19; thinking off = 17 (p=0.001).
- Identical arms disagree on 4–10 of 72 tasks. A single run cannot resolve a 2–3 task gain.
- LoRA, graph tools, multi-agent orchestration and prompt rewrites all failed to transfer.
- Time is binding: 120 × 8 min risks 12 h, but 5 min costs ~9 tasks. N is the validated
  compromise.

## 3. Candidate ideas

1. **Localize-First N** — N plus a mandatory first call to a BM25/AST localizer skill.
2. **N** — official sample prompt, 8 min, 28 calls, thinking 4096.
3. **V2 Check-Every-Edit** — N plus compile/import/test after every edit.
4. **Time-Sliced N (5 min)** — validated at 19/72; kills quality.
5. **Analyzer → Coder sub-agents** — context isolation; public evidence negative.
6. **Graph-tool navigator** — exact-ID resolver; community evidence negative.
7. **LoRA distillation** — copies exploration, not judgement; lost to base in every study.
8. **E4B zero-think** — small-model bonus hedge; public E4B 0.05–0.08.
9. **Test-oracle miner** — read the nearest existing test before editing; prompt-only, untested.
10. **Minimal-diff exactness gate** — assert issue strings and diff size; prompt-only, untested.

## 4. Brutal scoring (strategic, not measured probabilities)

| Idea | Win | Problem | Data | Track | Users | Sponsor tech | Not ChatGPT | Buildable | Non-generic | Hard-to-fake | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Localize-First N | 8 | 9 | 9 | 10 | 7 | 9 | 10 | 9 | 8 | 8 | **87** |
| N | 8 | 9 | 9 | 10 | 7 | 9 | 10 | 10 | 5 | 6 | **83** |
| V2 Check-Every-Edit | 7 | 9 | 9 | 10 | 7 | 9 | 10 | 9 | 6 | 6 | **82** |
| E4B zero-think | 6 | 8 | 9 | 10 | 7 | 9 | 9 | 10 | 6 | 5 | **79** |
| Test-oracle miner | 7 | 9 | 8 | 10 | 7 | 7 | 9 | 9 | 5 | 5 | **76** |
| Two-agent analyzer→coder | 6 | 8 | 8 | 9 | 6 | 8 | 9 | 7 | 7 | 6 | **74** |
| Graph-tool navigator | 4 | 7 | 8 | 9 | 6 | 7 | 9 | 7 | 5 | 4 | **66** |
| LoRA distillation | 4 | 7 | 8 | 9 | 6 | 9 | 9 | 5 | 6 | 5 | **68** |
| 5-minute N | 5 | 8 | 8 | 9 | 6 | 8 | 9 | 10 | 4 | 4 | **71** |

## 5. Ideas to kill

- **5-minute N**: measured 19/72 vs 28/72. The speed gain is not worth nine tasks.
- **LoRA distillation**: every credible study here lost to the plain base; no training runway.
- **Graph tools**: documented resolver failures; the top prompts explicitly forbid them.
- **Two-agent theatre**: more calls, worse public transfer; no measured gain.
- **Any new dashboard/UI/chat idea**: irrelevant to a pytest-scored competition.

## 6. Best winning idea

**Localize-First N** — the validated N agent with a mandatory, exact first call to
`localize-code` (BM25 over Python AST spans), then one minimal edit, one focused check,
and `submit_patch`.

- **Primary user**: the Gemma 4 agent under a 28-call, 8-minute budget.
- **Painful workflow**: burning 5–10 calls grepping and paging through a repo before the
  first edit; wrong fixes dominate failures.
- **Mechanism**: deterministic information retrieval imported from search engineering;
  offline, read-only, stdlib-only, <4,000 characters of output.
- **Why it is not generic**: it is a real ranking over the actual repository, not another
  prompt rewrite or chat wrapper.
- **Why now**: the harness exposes skills; the best public prompts leave localization
  unassisted; the deadline permits one paired test.

## 7. Why this can win

It is the only candidate that adds a real, inspectable capability without violating the
declarative rules or the 8-minute budget. On a real repo it ranked
`config.py:get_model_config` first for a configuration question. If it cuts 2–4 search
calls, that budget moves into editing and verification. If it does not beat N, we ship N;
the idea is falsifiable, which is more than any prompt rewrite offers.

## 8. Real data

- 129 published task snapshots (fastapi, rich, requests, httpx) with gold patches and tests.
- 72 locally scorable tasks where the gold patch passes and an empty patch fails.
- The official `swegemma` harness on one L4, identical to the scorer’s stack.
- Public leaderboard as a noisy secondary signal (58 tasks, one task = 0.017).

## 9. Sponsor-tech fit

Gemma 4 31B QAT is the base model; Google ADK is the runtime; the skill is stdlib Python
inside the sandbox. The localizer makes the local model more competent without a cloud
call, which is exactly the sponsor’s story.

## 10. Demo wow moment

Same task, two agents. The baseline pages through files; Localize-First N calls the
localizer, opens the top-ranked function, edits it, and passes the hidden tests. The
paired scoreboard is the proof: resolved/72 for N vs Localize-First N.

## 11. 30-second judge explanation

“We gave Gemma 4 a deterministic code localizer as its mandatory first move. It ranks the
repository’s functions against the issue with BM25 over AST spans, so the agent stops
wasting its 28-call budget and edits the right function sooner. We tested it head-to-head
against the best public prompt on the official scorer, and we only ship it if it resolves
more tasks.”

## 12. Weaknesses and fixes

| Weakness | Fix |
| --- | --- |
| Localization is not the dominant failure; wrong fixes are | Treat it as a budget saver, not a correctness fix; measure paired outcomes |
| The agent may ignore or malform the skill call | Mandatory exact call, once only, with a grep fallback |
| One 72-task run cannot resolve 2–3 tasks | Compare paired discordant outcomes; keep N if there is no win |
| Adds one call and several seconds | Cap output at 4k chars; call once; fall back immediately |
| Skill names must be kebab-case or compilation fails | `localize-code`; compiler test passed, `SkillToolset` present |

## 13. Final 10/10 checklist

| Test | Result |
| --- | --- |
| Can it win? | 8/10 — plausible, unproven |
| Real problem? | 9/10 — wasted calls and wrong fixes are real |
| Real data? | 10/10 — official snapshots and scorer |
| Specific track? | 10/10 — main track |
| Defined users? | 8/10 — the agent and the solo entrant |
| Sponsor tech essential? | 9/10 — local Gemma 4 + ADK |
| Not replaceable by ChatGPT? | 10/10 — it edits a real repo offline |
| Non-generic? | 8/10 — deterministic localizer, not a prompt clone |
| Hard-to-fake advantage? | 8/10 — a real ranking and a paired scoreboard |
| Compliant and buildable today? | 9/10 — compiled, packaged, eval running |

**Final verdict: 87/100 — strong contender. Build and test it; ship it only if the paired
72-task run beats N. Otherwise N is the final main-track entry, and E4B remains the
separate bonus hedge.**
