# Market — Localize

All numbers below are **assumptions or hypotheses**, not validated market data. They are
written as ranges so they can be replaced by evidence.

## Bottom-up estimate

| Input | Low | Base | High | Status |
| --- | ---: | ---: | ---: | --- |
| Teams building or operating coding agents | 10,000 | 30,000 | 80,000 | Hypothesis |
| Share working primarily in Python | 25% | 40% | 55% | Hypothesis |
| Share needing offline / self-hosted retrieval | 15% | 30% | 50% | Hypothesis |
| Reachable teams | 375 | 3,600 | 22,000 | Derived |
| Seats per team | 2 | 4 | 10 | Hypothesis |
| Annual price per seat | $120 | $240 | $600 | Hypothesis |
| Annual opportunity | $90k | $3.5M | $132M | Derived |

The base case is deliberately modest. The point is to identify which assumption must be
tested first: not TAM, but whether an agent team will pay to remove a navigation step.

## Segments

1. **Agent framework and harness teams** — highest urgency, shortest sales cycle, already
   measuring tool calls and resolve rate.
2. **Regulated / air-gapped enterprises** — highest willingness to pay, longest cycle.
3. **Individual agent builders** — open-source adoption, low ARPU, strong distribution.

## Competitive landscape

| Alternative | Strength | Weakness for this job |
| --- | --- | --- |
| grep / ripgrep | Universal, instant | No ranking; floods context |
| ctags / tree-sitter | Fast symbol index | Syntax only; not issue-aware |
| Embedding search (Sourcegraph, Cursor) | Semantic recall | Index, model, service; data leaves the machine |
| Repo maps (aider-style) | Compact overview | Static; not query-specific |
| Agent's own search loop | Flexible | Costs calls and context every task |

## Structural differentiation

- **Zero index**: works on a fresh checkout in one call.
- **Offline**: source never leaves the sandbox.
- **Deterministic**: same query, same ranking, reproducible traces.
- **Tiny surface**: stdlib Python, embeds in an agent skill or CLI.

## Evidence gaps

- No labeled issue-to-symbol benchmark yet at scale.
- No willingness-to-pay interviews.
- No measured resolve-rate gain outside the 72-task competition harness.
- Incumbent bundling risk is real and unquantified.
