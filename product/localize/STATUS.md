# Project Status — Localize

Last updated: 2026-12-02

## Built and verified

| Item | Status | Evidence |
| --- | --- | --- |
| Standalone Python package | VERIFIED | `src/localize/` |
| CLI (`localize rank`, `localize context`, `localize mcp`) | VERIFIED | Smoke tests |
| BM25/AST ranker | VERIFIED | 26/26 unit tests |
| Reusable `Index` for repeated queries | VERIFIED | Same ranking as `rank()`; benchmark speedup |
| Conditional `docs_src/` indexing | VERIFIED | Regression tests |
| Path and symbol-name signal | VERIFIED | +1.6 hit@1 on the issue benchmark |
| Best-symbol file boost | VERIFIED | +2.4 hit@1, +3.2 hit@5 |
| File-stem boost | VERIFIED | +1.6 hit@1, no top-1 regressions |
| Definition-site boost | VERIFIED | +2.4 hit@1, +1.6 hit@10 (docs-gated) |
| Read-only/offline constraints | VERIFIED | Stdlib only; no network calls; no writes |
| MCP stdio server | VERIFIED | Protocol tests + subprocess round-trip |
| Context pack with line numbers and budget | VERIFIED | Unit tests; 12k default cap |
| JSON schema version | VERIFIED | `schema_version: 1` |
| Wheel build and clean install | VERIFIED | `localize_code-0.1.0-py3-none-any.whl` on Python 3.9 and 3.12 |
| Labeled issue-to-file benchmark | VERIFIED | 125 tasks; 50.4% hit@1, 81.6% hit@5 |
| ADK/Gemma skill wrapper | VERIFIED | `submission_localizer_v2/skills/localize-code` |
| Competition bundles | VERIFIED | Official `adk_submission` validator |
| Dockerfile | WRITTEN, NOT BUILT | Docker daemon unavailable on this machine |
| CI workflow | WRITTEN, NOT RUN | `.github/workflows/ci.yml`; first run needs a remote |

## Not verified

- Willingness to pay.
- Resolve-rate gain for a strong agent outside the competition harness.
- A second labeled benchmark on a different repository family.
- Enterprise security review.
- Any revenue, customer, partnership or retention claim.

## Open technical questions

1. Does the localizer improve resolved tasks for a strong agent, or only reduce calls?
2. How much does the one-snapshot-per-repo approximation change the benchmark?
3. Is BM25 enough, or does the product need a local embedding option for semantic issues?
4. Can the sibling-module failure mode be fixed with import-graph context without
   reintroducing index cost?

## Launch blockers

- No design-partner interviews yet.
- No published package on PyPI; install is from source or wheel.
- The Docker image has not been built in this environment.

## Next highest-value actions

1. Run the benchmark on a second repository family (django, pandas, or scikit-learn).
2. Add an import-graph reranker for sibling modules and measure it on the same 125 tasks.
3. Run 5 design-partner interviews with agent teams.
4. Publish `localize-code` 0.1.0 to PyPI once the name is available.
5. Build and scan the Docker image in CI.
