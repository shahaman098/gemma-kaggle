# Product Thesis — Localize

## The job

When a coding agent receives an issue, it must find the few functions that matter inside a
large repository before it can edit anything. Today that search is paid in tool calls,
context tokens and latency. Localize turns it into one deterministic, offline ranking call.

## Customer

**Primary (design partner):** an AI platform or developer-experience team building an
autonomous coding agent on open-weight models (Gemma, Qwen, DeepSeek) and running it
offline, in a sandbox, or inside a customer's network.

**Secondary:** air-gapped or regulated engineering organisations that cannot send source
code to an embedding service; maintainers of CLI coding agents; CI triage tools.

**Buyer:** platform engineering lead or head of developer productivity. **User:** the agent
engineer. **Beneficiary:** the developer waiting on the agent.

## Problem

- Embedding search needs an index, a model, a service and a refresh pipeline.
- Grep returns too many matches and no call context.
- ctags and repo maps are syntactic but not ranked against the issue.
- Agents burn 5–10 of a 28-call budget before the first edit.

## Why now

Open-weight coding agents are good enough to run locally, and enterprises increasingly
require code to stay inside their network. The missing piece is cheap, reliable retrieval
that works with zero infrastructure.

## Wedge

Python repositories and SWE-style agents first. One command, no index, milliseconds,
read-only. The initial promise is narrow: **cut the calls and time before the first edit.**

## Value

- Fewer navigation calls, more budget for editing and verification.
- No data leaves the machine.
- Deterministic output for reproducible agent traces.
- Embeds in an agent skill or a shell pipeline.

## Differentiation

Not the BM25 algorithm. The defensible asset is the measured benchmark, the integration
surface (agent frameworks and harnesses), and the trust that comes from being offline,
read-only and dependency-free. A competitor can copy the algorithm; copying the
distribution and evidence takes longer.

## Why it could fail

Localization is not the dominant failure mode for strong agents; wrong fixes are. If the
product cannot show a measurable resolve-rate gain for a real agent, it is a convenience,
not a business. That is the first experiment, not an assumption.

## Expansion

Multi-language ASTs → call-graph context → test-to-code mapping → repository change
impact → a local code-intelligence layer for agents.
