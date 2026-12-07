# Go-to-Market — Localize

## Wedge

Open-source the core ranker (Apache 2.0). Sell the things a local library cannot provide:
maintained benchmarks, framework integrations, policy packs for air-gapped deployments,
and support.

## First 90 days

1. **Publish the benchmark.** A reproducible issue-to-symbol benchmark on permissively
   licensed repositories, with top-1/5/15 and latency. This is the credibility asset.
2. **Ship three integrations.** Google ADK skill, a generic CLI for SWE-agent-style
   harnesses, and a pre-commit/CI triage example.
3. **Recruit 10 design partners.** Agent teams already measuring tool calls or resolve
   rate. Ask for one workflow and one metric, not a testimonial.
4. **Publish one honest negative result.** If the localizer does not improve resolve rate
   for a strong agent, say so. Trust is the distribution strategy.

## Channels

| Channel | Why | First experiment | Success threshold |
| --- | --- | --- | --- |
| Open-source repo | Developers can inspect and embed | Launch with benchmark + tests | 100 stars / 20 external installs in 30 days |
| Agent framework integrations | Meets users where they build | PR to ADK/SWE-agent examples | One merged integration |
| Technical write-up | Evidence travels | Post the benchmark and failure analysis | 5 inbound design-partner conversations |
| Design partners | Real workflows and metrics | 10 interviews, 3 pilots | 3 pilots with a measured baseline |
| Air-gapped enterprises | Willingness to pay | 2 security reviews | 1 paid pilot |

## Positioning

**One line:** “Find the right function before your agent wastes its budget.”

**Proof:** a paired run on the same tasks, same model, same budget, with and without
Localize.

## Anti-patterns

- Do not sell “AI code search” against Sourcegraph; sell offline, zero-index retrieval for
  agents.
- Do not scale paid acquisition before activation and retention.
- Do not claim resolve-rate gains that were not measured.
