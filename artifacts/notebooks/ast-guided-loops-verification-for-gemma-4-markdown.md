
## [0]
# When Traceback Compression Lies: Verifiable Diagnostics for Gemma 4 SWE Agents — Executable Evidence

**Subtitle:** A falsification-tested, fail-open resource for preserving pytest evidence under CI log compression.  
**Author:** Mikhail Singatullin (`msingatullin`)  
**Competition:** [Gemma 4 Developer Agent Paper Track](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper)  
**Research manuscript:** [published Kaggle Writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/ast-guided-deterministic-gemma4-agent)  
**Source:** [GitHub](https://github.com/msingatullin/gemma-4-developer-agent) · Apache 2.0

## Abstract

Shortened pytest logs may silently lose failing-assertion evidence. Worse, an integrity certificate may incorrectly approve the damaged output if it shares the compressor's evidence-recognition bug. This resource comprises deterministic compression, an independent format-aware fail-open guard, versioned certificates, and CPU-only reproducible tests.

On **11 authentic failing pytest logs from eight upstream repositories**, B2 preserves a predefined diagnostic/header/summary marker contract on **11/11** logs versus **2/11** for head35 or tail35, at **72.01% fewer raw log bytes**. Eight synthetic terminal-format shifts per log (88 total) revealed **10/88** cases where the original compressor lost critical markers and its original certificate incorrectly returned `PASS`. An optional guard recovered the selected-marker contract to **88/88** and rejected **704/704** deliberate certificate-tamper controls; original 11-log outputs remained byte-identical. Safety required additional raw fallbacks (23→33 on the challenge). These outcomes are *not* 88 independent upstream bugs, full semantic preservation or extra solved Gemma issues.

In a separate pilot, Gemma 4 31B first-pass repair was **1/5** for Raw, B2 and tail35 on the same issue; B2 used **9.76% fewer reported API tokens** than Raw without improved issue resolution. Four of the five upstream issue IDs overlap inspirations for the synthetic tasks, limiting independence of task selection.

This executable companion Notebook preserves the original **31 strict component checks** and includes later real-failure log comparisons in Section 11, post-hoc repair caveats in Section 12, and a no-network/no-GPU evidence replay in **Section 13**. The Section 13 code uses a SHA256-pinned V5 source snapshot; that underlying code and its fixtures are unchanged in the editorial V6 resource release.


## [1]
## 1. Operating Constraints and Gemma 4 (31B QAT) Attention Mechanics

### Hardware Environments: Official Competition Runner vs. Edge Developer Deployments

To understand resource constraints, we must distinguish between two deployment profiles:
1. **Official Competition Cluster:** As specified in `HARNESS_README.md` §3.1, the official evaluation environment operates on **4 × NVIDIA L4 GPUs (96 GB GDDR6 total) with Tensor Parallelism (TP=4)**, distributing weights and KV cache across four accelerators.
2. **Edge Developer Workstation Deployment:** Individual researchers, private on-premise developers, and local continuous integration (CI) runners frequently operate on a **single edge accelerator (1 × NVIDIA L4 24GB or local workstation GPU)** without multi-GPU tensor-parallel orchestration. In this single-accelerator setting, memory headroom is strictly limited, making deterministic context management imperative.

### Architectural Specifications of `google/gemma-4-31B-it-qat-w4a16-ct`:
- **Weights:** INT4 pack-quantized weights (group size 32, FP16 activations), occupying $\approx 18.24$ GiB VRAM.
- **Total Transformer Layers:** $L = 60$.
- **Hybrid Attention:** 50 sliding-window attention layers (sliding window $W = 1024$ tokens, $H_{kv} = 16$ key-value heads, head dimension $d_k = 256$) and 10 full-attention global layers (every 6th layer, $H_{kv,\text{global}} = 4$, $d_{k,\text{global}} = 512$).
- **Query Heads:** $H_q = 32$.

### Analytical Analysis of KV Cache Growth Across Hybrid Attention Layers

For a context sequence of $T$ tokens stored in FP16 ($2$ bytes/scalar), memory allocation scales differently across sliding and global layers:

1. **Sliding-Window Attention Layers (50 layers):**
   Because sliding layers discard attention history beyond the active window $W = 1024$, their KV footprint saturates:
   $$M_{\text{KV,sliding}}(T) = 50 \times 2 \times H_{kv} \times d_k \times \min(T, 1024) \times 2 = 819,200 \times \min(T, 1024) \text{ bytes}$$
   When $T \ge 1024$, sliding KV memory is strictly capped at $838,860,800$ bytes $\approx 0.839$ GB ($0.781$ GiB).

2. **Global Full-Attention Layers (10 layers):**
   The 10 global layers maintain attention across the entire context depth $T$:
   $$M_{\text{KV,global}}(T) = 10 \times 2 \times H_{kv,\text{global}} \times d_{k,\text{global}} \times T \times 2 = 81,920 \times T \text{ bytes} = 80.0 \times T \text{ KB}$$

3. **Total KV Memory Footprint and Single-L4 Roofline Latency:**
   $$M_{\text{KV,total}}(T) = M_{\text{KV,sliding}}(T) + M_{\text{KV,global}}(T)$$
   - At $T = 1,024$ tokens: Total KV $= 0.859$ GiB. Total VRAM $= 19.15$ GiB ($4.85$ GiB safety headroom on 1× L4).
   - At $T = 8,192$ tokens (Deterministic AST bounded scope): Total KV $= 1.406$ GiB. Total VRAM $= 19.73$ GiB ($4.27$ GiB headroom).
   - At $T = 24,576$ tokens (Unconstrained multi-file exploration): Total KV $= 2.656$ GiB. Total VRAM $= 21.06$ GiB ($2.94$ GiB headroom).

Under the memory-bound autoregressive decoding regime (operational intensity $I \approx 1$ FLOP/byte), per-token generation latency follows $\tau(T) = \frac{(M_{\text{static}} + M_{\text{KV}}(T)) \times 1024^3}{\text{BW}_{\text{eff}} \times 10^9} \times 1000$. Expanding context from 8,192 to 24,576 tokens increases generation latency by $+6.36\%$ (from 87.2 to 92.7 ms/token after exact dimensional conversion) while shrinking buffer headroom from 4.27 GiB to under 2.94 GiB, significantly elevating PagedAttention fragmentation risk in multi-turn sessions on single-accelerator setups.

## [3]
## 2. Related Work and Positioning Against Prior Art

Autonomous software engineering agents have advanced rapidly across benchmark evaluations such as SWE-bench:

- **Hierarchical Inspection and Repair (`Agentless`):**
  Xia et al. (2024) demonstrated that complex multi-agent architectures often overcomplicate problem-solving, proposing a streamlined three-phase pipeline: localization $\rightarrow$ patch repair $\rightarrow$ patch validation. However, `Agentless` relies on multiple high-temperature LLM queries against frontier commercial models (GPT-4o, Claude 3.5 Sonnet) and multi-step file search heuristics. In an edge competition environment with zero external API access and an INT4 quantized local model, running multiple LLM-based filtering steps introduces fatal inference latency.

- **Iterative ReAct Loops (`SWE-agent`):**
  Yang et al. (2024) introduced dedicated Agent-Computer Interfaces (ACI) with file navigation commands (`search_file`, `scroll_down`). While effective with unconstrained context windows, these interfaces prompt local quantized models to perform continuous conversational reading, saturating context with redundant file bodies.

- **Code Graphs and Semantic Retrieval (`RepoCoder`):**
  Zhang et al. (2023) utilized cross-file semantic similarity and retrieval-augmented generation (RAG) for repository context. Building full repository code graphs on runtime containers requires heavy AST parsing and vector indexing libraries that frequently timeout during test suite execution.

### Supporting Deterministic Components (Not Individually Novel)

This suite integrates **standard deterministic components** as supporting infrastructure; neither Python AST indexing nor compile() is a new standalone method. The principal resource contribution is falsification-tested log compression, independent evidence checking and fail-open fallback in Sections 11–13:
1. **Zero LLM Overhead for Localization:** Symbol discovery relies entirely on Python's built-in `ast` visitor, extracting precise function and class line ranges in sub-millisecond latency without consuming model generation tokens.
2. **Native Pre-Flight Compilation Gate:** Catches syntax regressions, top-level return anomalies, and indentation corruptions in under 0.1 ms using Python's native `compile(mode='exec')` before initiating expensive container test suites.
3. **Multi-Format Traceback Compression:** Strips hundreds of lines of pytest session banners and captured stdout spam while attempting to preserve selected failing assertion lines, with evidence checking and fallback for unsupported formats (`E ...`), line pointers, and multiline exception messages across standard pytest (`--tb=auto`, `--tb=long`, `--tb=short`), native tracebacks (`--tb=native`), and standalone Python exception traces.

## [4]
## 3. Sub-Millisecond AST Symbol Indexer & Native Pre-Flight Compilation Gate

The AST indexer traverses Python code via `ast.NodeVisitor`, recording exact line boundaries for functions, classes, and async handlers without model inference.

The native pre-flight compilation gate uses Python's standard `compile(source, '<candidate_patch>', 'exec')`, verifying Python grammar, tokenization, and AST bytecode generation in under 0.1 ms before invoking containerized test runners.

## [6]
## 4. Multi-Format & Multi-Failure Traceback Compression Engine

Standard test runner execution generates between 150 and 600 lines of console output per run. Feeding this entire output into an INT4 quantized model causes immediate context dilution.

To address edge cases across diverse test runners, the compression engine handles multiple input formats:
1. **Standard Pytest Formats (`--tb=auto`, `--tb=long`, `--tb=short`):** Discards session banners, separates individual test failures, collapses captured stdout/stderr buffers, and strictly preserves failing code sites (`> ...`), line pointers, and **all diagnostic assertion lines (`E ...`)**.
2. **Native Python Tracebacks (`--tb=native` and Standalone Python):** Preserves the failing callsite frame and the complete multiline exception message block (`ExceptionName: ...` and all detail lines), while omitting intermediate framework frames.
3. **Untruncated Safe Fallback:** If a log cannot be partitioned into recognized failure blocks, the compressor returns the full filtered log without arbitrary line limits (`[:40]`), guaranteeing zero loss of terminal exception diagnostics.

## [8]
## 5. Comprehensive Benchmark: 31 Representative Scenarios with Line-Anchored Oracles

The `ASTVerificationBenchmark` evaluates the verification suite across **31 structured test scenarios** spanning four distinct operational domains:
- **Category A: Syntax & Structural Regressions (10 tasks):** Catches unterminated f-strings, top-level returns, unbalanced parentheses, unhandled await expressions, and indentation corruptions.
- **Category B: Context Slicing Efficiency (8 tasks):** Evaluates exact method and class line boundary extraction across representative Python repositories (FastAPI, Flask, Click, SymPy, Scikit-Learn, Django) with **hardened oracles that verify exact line coordinates AND normalized slice text matching**.
- **Category C: Traceback Log Explosions (8 tasks):** Tests compression of captured stdout buffers, multi-failure runs, and multi-line exception messages with **line-anchored regex oracles that strictly verify every individual diagnostic detail line** (including all 30 detail lines in TRC-08 without substring false passes).
- **Category D: Valid Clean Patches (5 tasks):** Confirms zero false rejections on valid syntactic modifications.

**Enforced Test Gate:** Every task is validated by strict ground-truth oracles. The execution cell terminates with an executable assertion (`assert len(failed_cases) == 0`), guaranteeing that any regression or incomplete extraction halts execution.

## [10]
## 6. Empirical Visualization: Dynamic Benchmark Results

The plots below are generated **dynamically from the executed benchmark DataFrame (`df_res`)**, completely eliminating hardcoded numerical arrays:

- **Plot 1: Context Token Consumption (Full Module vs AST Sliced):** Demonstrates the prompt token reduction achieved across Python repository benchmarks.
- **Plot 2: Measured Component Latency Distribution:** Displays the real microsecond execution latencies measured on CPU during the benchmark run for each component.

## [12]
## 7. Failure Mode Taxonomy: Edge Boundaries and Limitations

A rigorous scientific resource must explicitly delineate where its techniques fail. Analysis reveals three distinct operational boundaries where static AST verification alone is insufficient:

1. **Dynamic Metaprogramming and `__getattr__` Dispatch:**
   In heavily dynamic repositories (such as `django.db.models` or `sqlalchemy`), object attributes and query methods are frequently generated at runtime via metaclasses or dynamic `setattr()` calls. Because static AST inspection does not execute Python code, it cannot index dynamically registered symbols, falling back to broader file reading.

2. **Multi-Module Cross-Contract Changes:**
   When a bug fix requires simultaneous atomic edits across 3 or more modules (e.g. modifying an API schema in `schemas.py`, updating database models in `models.py`, and refactoring route handlers in `routes.py`), single-module AST slicing fails to capture cross-module dependency graphs. In these cases, agents require explicit repository-level symbol graph routers.

3. **Semantic Invariant Preservation:**
   While `compile(mode='exec')` guarantees 100% syntactic correctness, it cannot verify semantic intent. A syntactically valid patch may introduce subtle logical regressions or infinite loops that can only be detected by executing targeted unit tests.

## [13]
## 8. SWE Agent Integration Specification and Guardrails

To deploy this verification suite within the official Kaggle Agent Development Kit (ADK) container, the agent configuration specifies bounded tool budgets, sampling parameters, and operational guardrails for the agent loop:

## [15]
## 9. Conclusion and Open-Source Community Assets

The **AST-Guided Verification Suite** demonstrates that for edge-tier developer setups, deterministic static tooling provides measurable component-level efficiency gains. By offloading symbol discovery, syntax validation, and log compression to sub-millisecond CPU operations, the suite reduces prompt tokens by 44.6% on sliced symbols, compresses test failure logs by 30.6% on the original scoped fixtures, and intercepts invalid syntax locally in under 0.1 ms. These deterministic checks remain component-level tests, not an end-to-end agent success rate. Separate live Gemma 4 inference experiments have since been completed; see the independently scoped evidence and limitations below.

### Released Open-Source Artifacts:
- 💻 **Executable Benchmark Suite (`ASTVerificationBenchmark`):** Self-contained, runnable directly in this notebook with 31 strict, line-anchored ground-truth line, exception, and multiline assertion oracles.
- 🐙 **Open-Source Repository:** [github.com/msingatullin/gemma-4-developer-agent](https://github.com/msingatullin/gemma-4-developer-agent) (Apache 2.0 license).
- 📄 **Official Kaggle Paper Track Writeup:** Published on the [Google Gemma 4 Developer Agent Paper Track](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper).

## [16]

## 10. Additional Empirical Evidence (November 11, 2026)

**Separate study — not executed by this CPU Notebook.** The original 31-case benchmark above validates deterministic AST slicing, syntax interception, and diagnostic retention. A subsequent experiment obtained **15 genuine Gemma 4 31B QAT inference responses** on five authentic upstream repository issues (three Flask, two Requests), using a separate *private* free Kaggle 2×T4 GPU run. All 15 were checked against frozen prompt hashes and scored offline in isolated CPU containers with **zero scoring-harness errors**. This is independent of the CPU cells above.

| Frozen variant | Resolved authentic issues | Total API tokens across five cases |
|:--|--:|--:|
| A_raw (raw context) | **1 / 5 (20%)** | 41,013 |
| B2_assertion_aware (post-hoc compression) | **1 / 5 (20%)** | 37,009 |
| C_tail35 (35-line tail) | **1 / 5 (20%)** | 40,036 |

All three variants solved **the same Requests issue**, `psf__requests-1963`; the other four issues were unresolved for every variant. B2 used **9.8% fewer total API tokens** than A on this small pilot, but **neither B2 nor C improved the issue-resolution rate**. Five curated issues are insufficient to establish statistical noninferiority or generalization. Four of the five upstream issue IDs also inspired the synthetic corpus; issue selection is therefore not an independent held-out sample. This is not evidence of gold-patch leakage. These results must **not** be interpreted as 15 solved patches: there were 15 model responses but only one successful issue per variant.

An earlier, **separate 15-synthetic-task evaluation** made 120 preregistered Gemma 4 inference calls (A=30/30, B=25/30, C=30/30, D=22/30 isolated patch-test passes) plus 30 additional **post-hoc exploratory** B2 calls (29/30 passes). The synthetic results are not directly comparable with the five upstream issues.

**Reproducibility and provenance:**
- [Updated Paper Track writeup](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/ast-guided-deterministic-gemma4-agent)
- [Source code, frozen synthetic prompts, and public patch-evaluation artifacts](https://github.com/msingatullin/gemma-4-developer-agent/tree/main/paper/e2e_gemma_experiment)
- [Five upstream issues, evaluation controls, and status](https://github.com/msingatullin/gemma-4-developer-agent/blob/main/paper/STATUS.md)
- [Free-GPU collection code and CPU evaluator](https://github.com/msingatullin/gemma-4-developer-agent/tree/main/paper/kaggle_free_gpu)
- Private authentic-model response corpus SHA256: `7b9bddd1a410821db3bc4b509241fea8d18988340747d3a630706e19ef829ef2`; CPU scoring JSONL SHA256: `0dd65aea3355aaae5d16c7eb821aeb5ac2bf2bcfa00df8f4f97f383fd487930a`. These private response/score files are **not embedded or reproduced** in this public Notebook.

**Execution contract:** This additional section contains Markdown only. It downloads no model, requires no GPU, incurs no network calls in code, and does not modify any existing benchmark oracle or the outputs of the six original code cells.


## [17]
## 11. External-Repository Baseline Comparison — Eleven Authentic Failing Logs (November 11, 2026)

The **original retrospective study** examined eight genuine RED pytest failure logs from five upstream repositories (Flask 3, Requests 2, pytest 1, Sphinx 1, seaborn 1). A subsequent protocol [froze three further exact SWE-bench Lite issues](https://github.com/msingatullin/gemma-4-developer-agent/blob/main/paper/e2e_gemma_experiment/real_repo_sample/UNSEEN_3REPO_PRECOMMIT_20261111.md) from three previously unused source repositories (Xarray, Pylint, SymPy) **before running their RED→GREEN validations**. All three actual failing tests were reproduced at the pinned base commits and passed after applying the public gold patch **only to validate fixture eligibility**, never as a proposed model-generated repair.

| Method | Combined 11-log corpus byte reduction | Exact selected diagnostic/header/summary preservation |
|:--|--:|--:|
| Raw log | 0.00% | 11/11 |
| Head 35 lines | 63.97% | 2/11 |
| Tail 35 lines | 61.60% | 2/11 |
| Original v1 compressor | 67.41% | 11/11 |
| **B2 assertion-aware compressor** | **72.01%** | **11/11** |

On the separately frozen **three new source-repository logs**, B2 preserved selected markers in **3/3** versus fixed head/tail35 **0/3**, reducing raw bytes by **82.15%**. The 11-case pooled statistics are a **secondary aggregate**, not an 11-case preregistered random sample. These percentages measure **UTF-8 log bytes**, not Gemma API tokens, full log semantic equivalence, or issue-resolution rate.

An additional **88-case deterministic format-shift challenge**, described in Section 13 below, later exposed ten ANSI-colored critical-line losses and **ten false PASS decisions** in the original v1 certificate. That negative finding and its repaired optional guard are included rather than concealed.

**Independent public evidence:** [Original eight RED logs](https://github.com/msingatullin/gemma-4-developer-agent/blob/main/paper/e2e_gemma_experiment/real_repo_sample/REAL_LOG_FIXTURES_5REPOS_20261111.json), [three newly fixed RED→GREEN logs](https://github.com/msingatullin/gemma-4-developer-agent/blob/main/paper/e2e_gemma_experiment/real_repo_sample/REAL_LOG_FIXTURES_HOLDOUT3_20261111.json), [11-log combined secondary statistics](https://github.com/msingatullin/gemma-4-developer-agent/blob/main/paper/e2e_gemma_experiment/real_repo_sample/COMBINED_11ISSUES_8REPOS_SECONDARY_20261111.json), [complete format-robustness challenge and repair](https://github.com/msingatullin/gemma-4-developer-agent/tree/main/paper/robustness_challenge).


## [18]
## 12. Post-Hoc Real-Issue Patch-Application Recovery — Intermediate and Later Stages (November 11, 2026)

During a frozen five-authentic-issue pilot, a Gemma 4 A_raw response proposed two Flask Blueprint method changes but the original patch application produced a SYNTAX_ERROR. Audit showed two deterministic tool failures: an incorrectly indented sibling method in the generated snippet, and ambiguous matching of the __init__ method to the wrong class in the patch applicator.

A generic class-aware AST adapter now identifies the declared owner Blueprint and emits a safe single-file patch, without using any gold reference patch. **The original strict network-isolated Docker evaluator confirms that task pallets__flask-4045 is RESOLVED: both fail-to-pass and pass-to-pass tests pass.**

| Authentic real5 scoring | Original application | First-stage class-aware recovery |
|:--|--:|--:|
| A_raw | 1 / 5 resolved | **2 / 5 resolved** |
| B2_assertion_aware | 1 / 5 | 1 / 5 |
| C_tail35 | 1 / 5 | 1 / 5 |

This is **post-hoc recovery on the same five seen issues**, not additional model inference, not a pretrained model gain, and not independent generalization. The improved score is attributable to robust patch application, not to better language-model predictions. The first-pass A_raw model response, recovered candidate, adapter, 15-pair audit, and verification limitations are [publicly reproducible here](https://github.com/msingatullin/gemma-4-developer-agent/tree/main/paper/e2e_gemma_experiment/recovery/). An independent fresh public-file fetch and strict CPU Docker replay returned RESOLVED again.


**Later post-hoc work on the same five seen issues:** After additional static repair handling and a separate three-response free-GPU feedback experiment, the reported combined outcomes were **A_raw 3/5, B2 3/5, tail35 2/5**. The variants received different subsequent processing, and these are **not independent held-out tasks or proof that B2 causes a higher solve rate**. The preceding table is an intermediate result, not the final post-hoc tally. [Source and protocol caveats](https://github.com/msingatullin/gemma-4-developer-agent/blob/main/paper/COMPETITIVE_EVIDENCE_AUDIT_20261111.md).


## [19]
## 13. Executable Falsification, Guard and Peer Evidence (Frozen V5 Code Snapshot)

**This section runs directly in Kaggle's CPU kernel. The SHA256-pinned underlying source and fixtures remain compatible with the editorial V6 paper.** The next cell includes a compact SHA256-pinned archive of **ten public source/data files** from our GitHub repository; it needs **no internet, Kaggle API token, GPU, additional pip packages, model weights, or paid inference**. An independent Python subprocess replays our adversarial protocol and checks every outcome against a frozen row-level public summary.

**The negative result is deliberately retained.** When ANSI color escapes wrap critical `E ...` and `> ...` pytest failure lines, the original compressor discarded evidence in **10/88 synthetic transformations**. Our first certificate incorrectly approved those ten outputs. The new **optional** ANSI/CRLF/CI-aware fail-open guard improves the **selected marker-retention contract** from **78/88 to 88/88**; it rejects **704/704 deliberately corrupted certificate cases** while conservatively increasing raw fallbacks from **23 to 33**, and leaving all **11 original real-log outputs byte-for-byte unchanged** (72.01% corpus byte reduction).

The 88 transformations are eight artificial formatting perturbations of the same **11 already known authentic failing logs** — **not 88 new real repo issues, not 88 model calls**. The 704 perturbations are unit controls, not a held-out software benchmark. These integrity rules do **not** prove full semantic preservation, greater Gemma issue solve rate, or a prize placement.

**Same-model competitor transfer (separately reproduced from public archived predictions):** on a frozen reserved set of 90 SWE-bench Lite items, Maroof's genuine earlier-generated Gemma 4 **E4B** file-localization output was File@1 **49/90**; a deterministic no-inference reranker selected **51/90**. Four items were rescued, two regressed, exact paired McNemar `p=0.6875` (two-sided). This is a small **statistically nonsignificant** localization gain concentrated in one repository, **not evidence of superiority over the whole competing paper**, not new E4B inference, and not an issue-resolution test. The code cell independently recounts the 90 published outcome rows and recomputes the paired exact test.

**Provenance:** [prespecified 88-case challenge](https://github.com/msingatullin/gemma-4-developer-agent/blob/main/paper/robustness_challenge/PROTOCOL_20261111.md), [optional guard and source](https://github.com/msingatullin/gemma-4-developer-agent/tree/main/paper/robustness_challenge), [paired E4B comparison and caveats](https://github.com/msingatullin/gemma-4-developer-agent/tree/main/paper/peer_head2head).

