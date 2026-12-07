# Pricing — Localize

Pricing is a hypothesis. Nothing here has been validated by a paying customer.

## Model

Open-core.

| Tier | Price (hypothesis) | What is included |
| --- | --- | --- |
| Open source | Free | Ranker, CLI, Python library, docs, benchmark scripts |
| Team | $12 / seat / month | Support, managed benchmark dashboard, integration recipes |
| Enterprise | $15k–$50k / year | Air-gapped deployment support, custom language packs, security review, SLA |
| CI / usage | $0.01–$0.05 per run | Hosted ranking for pipelines that cannot install the package |

## Why customers might pay

The free library already runs locally. Paid value must come from things a lone library
cannot provide: maintained benchmarks, integration support, policy and audit artefacts for
regulated environments, and a response-time commitment.

## Unit economics (assumptions)

- Marginal compute cost per local run: ~$0 (the customer's CPU).
- Support cost per team: 1–2 hours per month at low volume.
- Gross margin at scale: 85–90% if support is pooled; lower if enterprise hand-holding
  dominates.
- CAC: founder-led sales for the first 10 customers; content and open source thereafter.

## Sensitivity

The business is sensitive to:

1. Whether teams will pay for retrieval at all rather than bundle it into their agent.
2. Enterprise support intensity.
3. Whether a hosted CI tier is needed or the local package is enough.

## What would change the model

- A measured resolve-rate lift would justify outcome-based or per-agent-run pricing.
- If the tool is only a developer convenience, the price collapses toward a support
  retainer or a free feature.
