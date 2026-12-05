# Corpus-construction options for the issue #5 repair

**Status:** decision aid only. The scientific owner has not chosen a
construction, no candidate benchmark has been accepted, and no
repaired-benchmark result exists. This file narrows the decision that
[`BENCHMARK_REBUILD_PREREGISTRATION.md`](BENCHMARK_REBUILD_PREREGISTRATION.md)
gates on; it does not make the decision and it does not change any measured
number.

## Why a decision is needed

The measured defect is precise: in the committed benchmark, 21 of 55 gold
answers appear in the 100-document corpus (38.2%). By difficulty the
answerable counts are easy 10/10, medium 10/10, hard 1/15, and very_hard
0/20; the 34 unanswerable questions are synthesis types whose gold answers
are composed sentences absent from every document (14 multi-hop, 6
conceptual, 3 cross-domain, 2 analogical). The repair gate,
`tools/check_benchmark_validity.py`, treats answerability as binary and must
pass before the seeded three-arm re-run is worth its compute.

That leaves a construction choice that automation cannot make, because it
changes what the benchmark measures.

## Options

| Option | Construction | What it preserves | What it costs or risks | Gate command |
|---|---|---|---|---|
| **A. Keep the restricted set as the final benchmark** | Declare the 21 answerable questions to be the benchmark of record. | Zero new corpus work; the restricted re-analysis already exists (`results/restricted_answerable.json`, `new_model_runs: 0`). | Not the full repair: the declared benchmark over-weights easy/medium questions and drops the synthesis types by construction. | `python tools/check_benchmark_validity.py --candidate <restricted.json>` |
| **B. Answer-preserving corpus expansion** | Keep all 55 questions and add documents that explicitly support the 34 currently unanswerable gold answers. | Original question set, difficulty labels, and comparability with the diagnosis. | Can make hard questions lexically easy if support documents state the composed answer verbatim; construction notes must say how each added document supports its question. | `python tools/check_benchmark_validity.py --candidate <expanded.json>` |
| **C. Supported-answer rewrite** | Keep the corpus mostly fixed and rewrite gold answers into spans the corpus actually supports. | Corpus stability; less risk of planting answers. | Changes the questions' answers and therefore the construct; requires owner sign-off question by question. | `python tools/check_benchmark_validity.py --candidate <rewritten.json>` |
| **D. Declared-type subset** | Publish a benchmark covering only declared answerable types, with synthesis types explicitly out of scope. | A valid claim for the declared scope without pretending the synthesis types were tested. | The paper must state the exclusion next to every ranking claim; the strict all-types gate is relaxed deliberately. | `python tools/check_benchmark_validity.py --candidate <subset.json> --no-require-all-types --min-answerable 1.0` |
| **E. Full rebuild** | New corpus plus new question set, with answerability designed in. | Cleanest scientific object; removes the original defect rather than patching it. | Highest construction cost; loses direct continuity with the 2026-09 and 2026-11 records except as history. | `python tools/check_benchmark_validity.py --candidate <rebuilt.json>` |

## Decision inputs the owner asked automation to keep fixed

- **No ranking claim before repair.** The current full-set arm numbers remain
  the historical record of a defective benchmark; only the restricted set
  supports a comparison claim today, and it supports the negative one.
- **The gate is pre-compute.** A candidate that fails
  `tools/check_benchmark_validity.py` is rejected before
  `tools/run_repaired_ablation.py` loads torch or a checkpoint.
- **The re-run is seeded and pre-registered.** Metrics, controls,
  statistics, and the success criterion are fixed in
  [`BENCHMARK_REBUILD_PREREGISTRATION.md`](BENCHMARK_REBUILD_PREREGISTRATION.md);
  a null Hybrid − RAG result is publishable and must be committed with the
  same prominence as a positive one.
- **Placeholders stay empty until measured.** Tables P1–P3 and Figure P1 are
  captions, not results. They may be filled only from a passing gate report
  and a committed ablation artefact.

## Automation's non-binding assessment

If the paper's claim is meant to be "on a valid extractive benchmark, the
Hybrid machinery still does not pay", option **D** is the fastest defensible
path. If preserving the original 55-question construct matters, option **B**
is the smallest change that can pass the strict gate, provided the added
support documents do not leak the composed answers verbatim. Options **C**
and **E** are scientifically cleaner but require more owner-authored
decisions. Option **A** is already measured and should remain the interim
analysis, not the full repair.

The owner decision needed is exactly one sentence naming A, B, C, D, or E;
everything after that is execution against the pre-registered gate.
