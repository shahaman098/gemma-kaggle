# Benchmark — Localize

## Method

Self-supervised localization benchmark:

1. Parse every Python file in a repository.
2. Keep documented functions with at least 60 characters of docstring.
3. Build a query from the docstring with the function name removed.
4. Rank the repository with `localize rank`.
5. Record whether the function appears in the top-1/5/15 symbols.

This measures whether the lexical ranker can recover a symbol from its own description
without seeing its name. It is **not** an issue-to-symbol benchmark.

## Results (2026-12-02)

| Repository | Cases | hit@1 | hit@5 | hit@15 |
| --- | ---: | ---: | ---: | ---: |
| `aipdv/idea-forge` backend | 10 | 40.0% | 40.0% | 40.0% |
| `lspecian` repo-tools scripts | 40 | 100.0% | 100.0% | 100.0% |

## Real issue-to-file case (2026-12-02)

Task: `fastapi_14492` — “Fix example of license identifier in documentation”.
Gold file: `docs_src/metadata/tutorial001_1_py39.py`.

| Version | Gold file in top-5 files | Rank |
| --- | --- | ---: |
| v1 (skips `docs_src/`) | No | not ranked |
| v2 (conditional `docs_src/`) | Yes | **1** |

v1's top files were library modules (`fastapi/openapi/models.py`,
`fastapi/applications.py`); v2 returned the exact gold file first. This is one curated
case chosen because it targets `docs_src/`, not a representative sample.

## Interpretation and caveats

- The 100% result is suspicious and should be treated as a leakage warning, not a
  capability result: docstrings in that repository are short, distinctive and often reuse
  the same identifiers as the body. The function name was removed, but other identifiers
  were not.
- The 40% result is a more realistic lower bound for description-only retrieval.
- Sample sizes are small and the repositories are not representative of hidden SWE tasks.
- The benchmark says nothing about whether a ranked file receives a correct patch.

## Labeled issue benchmark (now exists)

The benchmark this document called for is implemented:
[`benchmark-issues.md`](benchmark-issues.md).

- 125 tasks across fastapi, rich, and requests.
- Query: the real problem statement. Label: source files changed by the gold patch.
- Shipped ranker: **50.4% hit@1, 81.6% hit@5, 88.0% hit@10, MRR 0.626**.

That is now the primary evidence. The self-supervised results above are retained for
reproducibility only; they are not used in the product claim.
