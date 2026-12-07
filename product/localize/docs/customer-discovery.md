# Customer Discovery — Localize

No interviews have been conducted. This document is the script and the plan, not evidence.

## Ideal customer profile (hypothesis)

- Builds or operates an autonomous coding agent.
- Runs open-weight models (Gemma, Qwen, DeepSeek) locally, in a sandbox, or on-prem.
- Measures tool calls, time-to-first-edit, resolve rate, or cost per task.
- Has a repository large enough that navigation is a real cost (roughly 10k+ files).

## Recruitment

- Agent framework and harness maintainers.
- Platform teams with an internal SWE agent.
- Security-sensitive engineering organisations that block source-code egress.

## Interview script (20 minutes)

1. Walk me through the last task your agent failed. Where did it spend its calls?
2. How does the agent find the relevant files today — grep, embeddings, repo map, model judgment?
3. What does that cost you per task in calls, latency, or tokens?
4. Have you measured time-to-first-edit? What is it?
5. What happens when retrieval returns too much or the wrong file?
6. Which constraint matters most: offline operation, latency, accuracy, or cost?
7. What would you need to see before adding a new retrieval step to the agent?
8. Who owns that decision, and what is the approval process?
9. What do you pay today for code search or retrieval, if anything?
10. Can I run a paired test on 20 of your tasks with and without Localize?

## Pilot proposal (hypothesis)

- Scope: 20 representative tasks, same model, same budget.
- Arms: baseline agent vs baseline + Localize as the first call.
- Primary metric: resolved tasks.
- Secondary: calls before first edit, total calls, wall-clock, tokens.
- Success: no loss in resolved tasks and a measurable reduction in navigation cost.
- Duration: one week.

## What would kill the product thesis

- Teams already get adequate localization from their model or harness.
- The paired test shows no call reduction or a resolve-rate loss.
- The buyer will not pay for a retrieval step that is not visible in the demo.
