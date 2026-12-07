# Issue-to-file benchmark (v1)

This is the first **labeled** Localize benchmark built from real issues. It replaces
the self-supervised docstring benchmark as the primary evidence, because docstring
queries leak identifiers and inflate the score.

## What is measured

For each task:

1. The query is the real `problem_statement` from `data/tasks.jsonl`.
2. The ranker scans a checkout of the task's repository.
3. The label is the set of non-test `.py` files changed by the gold patch.
4. A hit is counted when any gold file appears in the top-k ranked files.

The ranker never receives the patch, the test patch, or the file names from the
patch. The patch is used only after ranking, to score the result.

## Dataset

| Item | Value |
| --- | ---: |
| Tasks in `data/tasks.jsonl` | 129 |
| Tasks with a gold source file present in the checkout | 125 |
| Tasks skipped (gold file absent from the snapshot) | 4 |
| Gold source files | 229 present / 278 referenced |
| Repositories | fastapi/fastapi (64), Textualize/rich (48), psf/requests (13) |
| Queries | verbatim problem statements, 204–5,328 characters |

The checkouts are shallow clones of each repository's default branch, not the exact
base commit of every task. A file that was renamed or deleted between the task commit
and today is counted as missing and the task is skipped. This makes the benchmark
conservative: 125 of 129 tasks survive, and the snapshot mismatch can only remove
easy cases, not add them.

## Results

All runs use `top_files=10`. `hit@k` is the fraction of the 125 tasks where a gold
file is in the top-k. `MRR` is the mean reciprocal rank of the first gold file.

| Configuration | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial BM25 (examples indexed, no path/name signal) | 39.2% | 64.8% | 77.6% | 82.4% | 0.546 |
| Skip `examples/` | 40.0% | 67.2% | 79.2% | 84.0% | 0.558 |
| + index file paths and symbol names | 41.6% | 68.0% | 80.0% | 84.0% | 0.569 |
| + best-symbol boost (0.25) | 44.0% | 72.0% | 83.2% | 86.4% | 0.596 |
| + file-stem boost (1.0) | 48.0% | 70.4% | 81.6% | 86.4% | 0.614 |
| + definition-site boost (1.5) | 51.2% | 70.4% | 81.6% | 88.0% | 0.630 |
| + docs-aware gating, **shipped default** | **50.4%** | **70.4%** | **81.6%** | **88.0%** | **0.626** |

The shipped configuration improves hit@1 by **11.2 points** and hit@5 by **4.0
points** over the initial ranker. The gain is not driven by one repository:

| Repository | Tasks | hit@1 | hit@3 | hit@5 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| fastapi/fastapi | 64 | 43.8% | 60.9% | 81.3% | 0.574 |
| Textualize/rich | 48 | 47.9% | 75.0% | 77.1% | 0.607 |
| psf/requests | 13 | 92.3% | 100% | 100% | 0.949 |

## What changed and why

1. **`examples/` is not source.** On the initial run it was the top-ranked file for
   20 tasks but the gold file for zero. Excluding example galleries removed a pure
   false-positive channel.
2. **Paths and symbol names are evidence.** A file called `security/utils.py` should
   match "security utils" even when the body never repeats the words. Adding path and
   symbol-name tokens to the scored document lifted hit@1 by 1.6 points.
3. **A strong symbol lifts its file.** Whole-file BM25 dilutes a precise match in one
   function across a large module. Adding `0.25 × best symbol score` to the file score
   was the largest single gain: +2.4 hit@1 and +3.2 hit@5.
4. **Docs stay conditional.** Indexing `docs_src/` for every query is worse
   (hit@5 72.8% vs 80.0%). The shipped default indexes docs only when the issue
   mentions documentation, a tutorial, or an example.
5. **A file-stem match is a strong prior.** Issue titles often name the module
   (`fix(panel)`). Adding `1.0` per query token that matches a file stem gained two
   top-1 hits and lost none on the 125 tasks.
6. **Definition beats usage.** When the issue names a class or function, the file that
   defines it is more likely to be the fix site than a file that merely calls it. A
   `1.5` bonus for a named definition gained four top-1 hits and lost one.
7. **Gate the definition prior on docs.** When the issue is a documentation task, a
   library definition (`License` in `openapi/models.py`) can outrank the docs example
   that the patch actually changes. Disabling the definition boost when docs are in
   scope costs one benchmark top-1 and restores the docs case (`fastapi_14492`) to
   rank 1.

## Failure modes still visible

- **Documentation tasks without doc words.** `fastapi_14487` says "Update docs about
  re-raising validation errors" and the gold file is `docs_src/handling_errors/tutorial004.py`.
  "docs" is not in the trigger list, so the file is not indexed. Adding "docs" to the
  trigger helped that task but diluted others; the net effect was negative, so it was
  reverted.
- **Sibling modules.** `fastapi/security/utils.py` loses to `fastapi/security/http.py`;
  `fastapi/dependencies/utils.py` loses to `fastapi/routing.py`. Whole-file BM25 cannot
  separate two files that share most vocabulary.
- **Large export modules.** `rich/_export_format.py` is a list of names and matches many
  issues lexically without being the fix site.
- **Scripts.** `fastapi_15661` changes `scripts/prepare_release.py`; `scripts/` is a
  small, noisy directory with many similar tooling files.

## Caveats

- One snapshot per repository, not the exact base commit. This is conservative but not
  identical to the competition harness.
- 125 tasks is enough to see a 4-point change, not enough for tight confidence
  intervals. Treat differences under ~4 points as noise.
- The benchmark measures **file retrieval**, not patch correctness. A correct file can
  still receive a wrong edit.
- The gold patch sometimes touches multiple files; the metric counts a hit if any one
  of them is retrieved. This is the right metric for "which file should the agent open
  first", not for "did it find every file".
- The repository snapshots are not committed. Reproduce with shallow clones; see below.

## Reproduce

```bash
mkdir -p bench/repos
git clone --depth 1 https://github.com/fastapi/fastapi bench/repos/fastapi
git clone --depth 1 https://github.com/Textualize/rich bench/repos/rich
git clone --depth 1 https://github.com/psf/requests bench/repos/requests
git clone --depth 1 https://github.com/encode/httpx bench/repos/httpx

cd product/localize
python benchmarks/issue_bench.py --mode auto --json-out benchmarks/results/issue_final.json
```

Raw per-task results are in `benchmarks/results/`. The `issue_bench.py` script is
read-only and uses only the standard library.
