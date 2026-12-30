# Results

**This file records what was measured, what was re-measured, and what could not be measured.
Negative results are reported in full and are not omitted.**

Section 1 is the retraction record, kept here as supporting evidence. The narrative version —
what was claimed, why each claim failed, what was changed — is in
[`../docs/INTEGRITY.md`](../docs/INTEGRITY.md), which is the document to read first.

Two independent sets of measurements are recorded here:

1. **Lexical baselines** on the Tier-2 dataset (cheap, CPU-only, no GPU) — §1–§5.
2. **Real Hybrid vs RAG vs CAG ablation** across all four branches, running the actual
   BART-large + `all-mpnet-base-v2` pipeline — §6.

Everything is reproducible from code in this repository.

---

## 1. Retracted claims

The README (before this branch) led with four claims. All four are retracted.

| Claim | Status | Evidence |
|---|---|---|
| "57.5% F1 improvement over standalone RAG" | **Retracted — unsupported** | No shipped code produces 0.247 or 0.389. Both values originate in hand-written JSON. |
| "State-of-the-art comparison with FiD, T5-FiD, and DPR+FiD baselines" | **Retracted — false** | Those three "baselines" were dictionary lookups, not models. |
| "38.1% of human expert performance" (Tier 3) | **Retracted — no human study** | Expert responses are hardcoded strings in `retracted/expert_evaluation.py`. |
| "Statistical significance across all evaluation tiers" | **Retracted — not computed** | Tier-2 code compares a t-statistic to hardcoded constants; it never computes a p-value. |

### 1.1 The baselines were dictionaries, not models

`retracted/option3_full_scale_evaluation.py` (1,177 lines) defines six "systems". None use machine
learning. A representative excerpt from the RAG baseline:

```python
def _pattern_based_extraction(self, q_lower: str) -> str:
    patterns = {
        'capital of france': 'Paris',
        'created python': 'Guido van Rossum',
        'tallest mountain': 'Mount Everest',
        # ... ~30 more
    }
    for pattern, answer in patterns.items():
        if pattern in q_lower:
            return pattern[answer] if False else answer
    return "No pattern match"
```

The "FiD", "T5-FiD", and "DPR+FiD" baselines are the same construct. The T5 baseline is:

```python
def _t5_generate(self, question: str, passages: List[str]) -> str:
    """T5-style generation"""
    # Simulate T5's generation approach
    if 'capital of france' in q_lower:
        return 'Paris'
```

No T5, FiD, or DPR checkpoint is loaded anywhere in that file. The reported ranking therefore
measured dictionary coverage, not retrieval quality.

### 1.2 Corroborating evidence

1. **Physically impossible timing.** `retracted/results/option3_ultimate_evaluation_results.json`
   records an average response time of `8.94e-06` seconds for CAG. BART-large cannot produce a
   token in under a millisecond on any hardware.
2. **The Tier-1 numbers are not produced by any code.** Grepping all of `src/` for the two
   values the headline claim is computed from returns no matches.
3. **The repository contradicts itself.** `retracted/results/validated_experimental_results.json`
   says RAG=0.247, Hybrid=0.389 (+57.5%); `retracted/results/updated_results.json` says
   RAG=0.215, Hybrid=0.381 (+77.2%). Neither is read by any code.

### 1.3 "Statistical significance" was never computed

```python
if abs(t_statistic) > 2.58:  significance = "Highly Significant (p<0.01)"
elif abs(t_statistic) > 1.96: significance = "Significant (p<0.05)"
```

Those are two-sided normal approximations, valid only for large *n*; at n=55 the correct
critical value for p<0.05 is t≈2.01. No p-value is computed, no normality check is performed,
and no multiple-comparison correction is applied. The field is named `p_value_estimate` — a
string, never a number.

### 1.4 The training loss could not train — silently

`HybridRAGCAG.compute_generation_loss` returned:

```python
avg_f1 = np.mean(f1_scores)
return torch.tensor(1.0 - avg_f1, requires_grad=True)
```

`avg_f1` is a `numpy` float over decoded strings — a **constant wearing a grad flag**. The
precise failure mode is not the obvious one: `backward()` on this tensor **does not raise**.
Being a leaf, it is a valid scalar to autograd, so `backward()` returns normally,
`param.grad` stays `None`, and the optimizer step does nothing:

```
param grad after backward(): None
param changed: False
```

Training would appear to run for the configured 5 epochs with every weight still at
initialisation. No exception, no NaN, no warning — which is how it survived in the repository.
This is worse than a crash: a crash at least tells you something is wrong.

**Fixed** in `src/trainable_losses.py`: BART's own teacher-forced cross-entropy
(`grad_fn = NllLossBackward0`; 91/91 generator parameters receive gradient; total |grad| = 76.17),
plus an InfoNCE contrastive term scored by the generator rather than a frozen encoder.
Sequence F1 is retained as a *metric*, not a loss. `tests/test_loss_differentiable.py`
(7 tests) asserts this.

### 1.5 Fake evaluations can no longer silently regenerate fake results

Both retracted scripts wrote to hardcoded `/mnt/user-data/outputs/` paths. They now refuse to
run without an explicit opt-in flag, and when forced write only to `retracted/results/UNSAFE_*.json`:

```bash
$ python retracted/expert_evaluation.py
REFUSING TO RUN: the 'human expert' responses in this script are
hardcoded strings in this file. No human study took place.
```

| Script | Opt-in flag | Forced output |
|---|---|---|
| `option3_full_scale_evaluation.py` | `--i-know-this-is-fake` | `retracted/results/UNSAFE_option3_fabricated_results.json` |
| `expert_evaluation.py` | `--i-know-these-arent-human` | `retracted/results/UNSAFE_expert_simulated_results.json` |

### 1.6 The README's usage example could not run

It imported `HybridRAGCAGSystem` and called `.index_corpus()` / `.answer_question()`.
**None exist** — the example raised `ImportError` on line 1. The README now documents the real
API. The documented `--evaluation_tier` flag was also phantom; it now exists and warns that
Tier 1 has no reproducible implementation.

---

## 2. Lexical baselines (re-measured)

`src/honest_baselines.py` replaces the dictionaries with real TF-IDF and Okapi BM25, paired
with a coverage-weighted extractive selector. numpy/scikit-learn only — no GPU, no network.

| System | token-F1 | EM | Answer containment |
|---|---|---|---|
| TF-IDF + Extractive | 0.177 | 0.000 | 0.309 |
| BM25 + Extractive | 0.177 | 0.000 | 0.309 |
| Oracle extractive (ceiling) | 0.187 | 0.000 | 0.382 |

### 2.1 Why the ceiling is so low

**Only 21 of 55 gold answers (38.2%) appear anywhere in the 100-document corpus.**

| Difficulty | Gold answer present in corpus |
|---|---|
| easy (10) | 10/10 — 100% |
| medium (10) | 10/10 — 100% |
| hard (15) | 1/15 — 7% |
| very_hard (20) | 0/20 — **0%** |

For 34 of 55 questions no retrieval system can produce the gold answer. The oracle ceiling is
therefore F1 0.187, and **the retracted "Hybrid 0.276" is above it** — direct arithmetic proof
that the number was not measured on this dataset.

---

## 3. Statistical comparison (lexical)

| Comparison | Mean ΔF1 | Bootstrap 95% CI | Wilcoxon p |
|---|---|---|---|
| BM25 − TF-IDF | 0.000 | [0.000, 0.000] | not applicable (0 non-zero differences) |

Both retrievers selected identical sentences on all 55 questions. Reported as inconclusive,
not as "no difference".

---

## 4. What was NOT run (lexical tier)

| Item | Status | Reason |
|---|---|---|
| FiD / T5-FiD / DPR+FiD | **NOT RUN — never existed** | Labels referred to dictionary lookups. |
| Tier 3 "expert" comparison | **WITHDRAWN** | "Human expert" responses are hardcoded strings. |

---

## 5. Implementation changes

| Change | File | Addresses |
|---|---|---|
| Real differentiable loss; F1 demoted to a metric | `src/trainable_losses.py` (new) | §1.4 |
| Legacy loss deprecated, no longer fake-flagged | `src/hybrid_rag_cag_system.py` | §1.4 |
| Fabricated eval refuses to run; output forced to `UNSAFE_*` | `retracted/option3_full_scale_evaluation.py` | §1.5 |
| Simulated "human expert" eval refuses to run | `retracted/expert_evaluation.py` | §1.5 |
| `--evaluation_tier` flag now exists and warns | `retracted/train_and_evaluate.py` | §1.6 |
| Usage example matches the real API | `README.md` | §1.6 |
| Regression tests for the loss | `tests/test_loss_differentiable.py` (new) | §1.4 |
| Real baselines replacing the dictionaries | `src/honest_baselines.py` (new) | §1.1, §2 |

---

## 6. Real Hybrid vs RAG vs CAG ablation

This section is new. Unlike §2, it runs the **actual system**: a real `all-mpnet-base-v2`
bi-encoder, a real FAISS `IndexFlatIP` index, and real `facebook/bart-large` decoding, over the
same 55 questions, on all four branches of this repository.

Reproduce with:

```bash
python src/real_ablation.py --branch <name> --out results/ablation_<name>.json
```

**Setup.** The RAG arm is greedy (`num_beams=1`, `do_sample=False`). The CAG and Hybrid arms ask
for five candidates, which the generator produces with a beam search followed by a
nucleus-sampling pass (`do_sample=True`, `top_p=0.9`, `temperature=0.7`); the runs recorded
below were not seeded. See §9.4 — this was found after the fact, and the `decoding` field in
these artefacts describes only the RAG arm. The three arms share every component except the
one under test:

- **RAG** — retrieve + rerank, single decode
- **CAG** — multi-candidate generation, **no retrieval**, contrastive selection
- **Hybrid** — retrieve + rerank + multi-candidate + contrastive selection

Hardware: 2 vCPU, 3 GB RAM, no GPU. All 12 arm-runs completed at n=55 with 55 unique questions.

### 6.1 Branch inventory

Four branches exist. There are no tags, no releases, and no forks. One pull request has ever
been opened (#25, against `review-fixes`, still open).

| # | Branch / PR | First commit | Latest commit | Commits | PR |
|---|---|---|---|---|---|
| 1 | `main` | 2025-11-16 | **2026-09-22** | 16 | — |
| 2 | `review-fixes` | 2025-11-16 | **2026-09-26** | 17 | #25 (opened 2026-09-26, open) |
| 3 | `improve/real-model` | 2025-11-16 | **2026-09-27** | 20 | — |
| 4 | `mavis/verify-and-reproduce` | 2025-11-16 | **2026-09-30** | 19 | — |

All four descend from the same 2025-11-16 root. Dates are branch/PR dates, not measurement
dates; every branch was measured identically under the same conditions.

### 6.2 Results by branch (dated)

F1 / EM / containment, n=55 per cell.

| Branch | Date | RAG F1 | CAG F1 | Hybrid F1 | Hybrid cont. | RAG cont. | CAG cont. | EM (all) |
|---|---|---|---|---|---|---|---|---|
| `main` | 2026-09-22 | 0.1892 | 0.1705 | 0.1821 | 0.2727 | 0.3273 | 0.0182 | 0.0000 |
| `review-fixes` (#25) | 2026-09-26 | 0.1892 | 0.1705 | 0.1821 | 0.2727 | 0.3273 | 0.0182 | 0.0000 |
| `improve/real-model` | 2026-09-27 | 0.1892 | 0.1705 | 0.1822 | 0.2727 | 0.3273 | 0.0182 | 0.0000 |
| `mavis/verify-and-reproduce` | 2026-09-30 | 0.1892 | 0.1705 | 0.1822 | 0.2727 | 0.3273 | 0.0182 | 0.0000 |

Wall clock per arm (seconds), same run:

| Branch | Date | RAG | CAG | Hybrid |
|---|---|---|---|---|
| `main` | 2026-09-22 | 607 | 2322 | 4909 |
| `review-fixes` | 2026-09-26 | 1974 | 2328 | 4909 |
| `improve/real-model` | 2026-09-27 | 1974 | 1321 | 4910 |
| `mavis/verify-and-reproduce` | 2026-09-30 | 1938 | 1316 | 4910 |

### 6.3 The four branches are behaviourally identical

RAG is **bit-identical** across all four branches (0.1892 / 0.3273). CAG is identical too
(0.1705 / 0.0182). Hybrid differs only in the fourth decimal (0.1821 vs 0.1822).

Two of these branches contain substantial code changes — a rewritten differentiable loss, a
new honest-baselines module, retraction edits across five files. **None of it changed a single
output.** This benchmark cannot distinguish the branches, which is itself the finding: the
reported differences between them are smaller than the benchmark's ability to resolve anything.

The Hybrid arm's fourth-decimal wobble has a mechanical explanation, found later and recorded
in §9.4: that arm samples, and the runs were not seeded. RAG and CAG are bit-identical because
the candidates that win their selection happen to be the deterministic ones.

### 6.4 Hybrid does not beat RAG

Paired per-question tests (identical on every branch; `main` shown):

| Comparison | Metric | Mean Δ | Bootstrap 95% CI | Wilcoxon p | Verdict |
|---|---|---|---|---|---|
| Hybrid − RAG | F1 | −0.0071 | [−0.0188, +0.0043] | 0.568 | not significant |
| Hybrid − RAG | containment | −0.0545 | [−0.1273, +0.0182] | n/a (5 non-zero) | not significant |
| Hybrid − CAG | F1 | +0.0115 | [−0.0137, +0.0361] | 0.402 | not significant |
| Hybrid − CAG | containment | +0.2545 | [+0.1455, +0.3818] | 0.0002 | **significant** |
| RAG − CAG | F1 | +0.0187 | [−0.0047, +0.0420] | 0.148 | not significant |
| RAG − CAG | containment | +0.3091 | [+0.1818, +0.4364] | <0.0001 | **significant** |

**The Hybrid pipeline is worse than plain RAG on both metrics** (F1 0.1821 vs 0.1892;
containment 0.2727 vs 0.3273) at **2.5× the wall clock** (4909 s vs 607–1974 s). The difference
is not statistically significant, so the honest reading is: *the additional machinery shows no
measurable benefit and costs substantially more.*

**CAG is broken as an ablation.** With no retrieval, its containment is 0.0182 — it essentially
never produces text containing the gold answer.

---

## 7. Why it fails — failure diagnosis

Following the Ragas-style approach (context recall, faithfulness, dead zones, question
clusters) rather than reporting one aggregate accuracy number. Reproduce with
`python src/diagnose_failures.py`; full output in `results/diagnosis.json`.

### 7.1 Context recall

Does the retrieved set actually contain the evidence?

| k | Gold answer in top-k retrieved docs |
|---|---|
| 1 | 20/55 — **36.4%** |
| 3 | 21/55 — 38.2% |
| 5 | 21/55 — 38.2% |
| 10 | 21/55 — 38.2% |

**Recall@1 equals recall@10.** Of the 21 retrievable answers, **20 rank first**. Retrieval is
not the problem, and no amount of retriever work would change these numbers.

### 7.2 Where the evidence is actually lost

| Layer | Count | Share | Recoverable? |
|---|---|---|---|
| Gold answer absent from the corpus entirely | 34/55 | **61.8%** | **No** — no retriever can return it |
| Gold answer present but ranked below top-10 | 0/55 | **0.0%** | — |
| Answer at rank 3 | 1/55 | 1.8% | yes |
| Answer at rank 1 | 20/55 | 36.4% | yes |

**Retrieval contributes exactly zero failure.** The entire deficit is a corpus gap.

### 7.3 The failure is question-type specific

| Difficulty | Context recall@10 |
|---|---|
| easy (10) | 10/10 — 100% |
| medium (10) | 10/10 — 100% |
| hard (15) | 1/15 — 6.7% |
| very_hard (20) | 0/20 — **0%** |

The 34 unrecoverable questions are almost entirely **synthesising** types: 14 multi-hop,
6 conceptual, 3 cross-domain, 2 analogical, plus 9 singletons. Their gold answers are
*composed* sentences, not spans that exist in any document:

| Type | Gold answer (truncated) |
|---|---|
| multi-hop | "They are complementary processes where photosynthesis pr…" |
| multi-hop | "Both were Italian Renaissance artists who created master…" |
| multi-hop | "Mount Everest at 8,848 meters is much taller than the Ei…" |

These demand synthesis the corpus was never built to support. This is a dataset defect, not a
model defect.

### 7.4 Embedding dead zones

| Metric | Value |
|---|---|
| Documents never retrieved across 55 queries | 2/100 (2.0%) |
| Documents retrieved ≤1 time | 9/100 (9.0%) |

The corpus has few true dead zones. This is consistent with 7.1: documents are reachable, they
just don't contain the answers being asked about.

### 7.5 The contrastive reranker is a no-op

`ContrastiveReranker.rerank` re-encodes the retrieved documents and re-scores them by cosine
similarity to the question — using **the same encoder and the same metric the dense retriever
already used**:

```python
query_embedding = self.encoder.encode([query])       # all-mpnet-base-v2
doc_embeddings = self.encoder.encode(documents)       # same encoder
similarities = F.cosine_similarity(...)               # same cosine
sorted_indices = similarities.argsort(descending=True)[:k]
```

Measured on all 55 questions (`src/reranker_check.py`, `results/reranker_check.json`):

| Measurement | Value |
|---|---|
| Questions where the reranked **order** equals the dense order | **55/55 (100%)** |
| Questions where reranking changed top-1 correctness | **0** |
| Dense top-1 context recall | 36.4% |
| Reranked top-1 context recall | 36.4% |
| Dense top-k context recall | 38.2% |
| Reranked top-k context recall | 38.2% |

The reranker recomputes the retriever's own scores and produces **exactly the same ordering
every time**. It cannot reorder except through numerical noise. It is dead weight that costs an
extra encode of 10 documents per query.

This is not a tuning problem — the component cannot do anything the retriever has not already
done. Either it needs a genuinely different scoring model (a cross-encoder, a lexical signal),
or it should be removed.

Note this also confirms the §7.1 recall figures apply to the full pipeline, not just the dense
stage, because the reranker leaves them unchanged.

### 7.6 Metric ceiling

| Gold-answer length | Count |
|---|---|
| 1–3 words | 25 |
| 4–8 words | 17 |
| 9–20 words | 9 |
| 21+ words | 4 |

Most golds are short. Token-F1 against a long extractive sentence is capped near
1/length, which is why containment (0.327) exceeds F1 (0.189) for RAG. That gap is a metric
artefact, not a quality difference.

### 7.7 The generator cannot answer questions

`facebook/bart-large` is a pretrained LM, never instruction-tuned for QA. Given the repo's
prompt it echoes the prompt. Measured in `src/diagnose_generator.py`:

| Decoding variant | Echoes prompt |
|---|---|
| default (branch settings) | yes |
| `num_beams=5` | yes |
| `forced_bos_token_id` | yes |
| nucleus sampling (top_p 0.9) | yes |

**4 of 4 echo.** No decoding flag fixes it. This is why EM is 0.0000 on all twelve runs.

---

## 8. What would actually improve it

Ranked by measured impact per unit of effort. The ceiling test
(`python src/ceiling_test.py`, `results/ceiling.json`) measures what a fixed reader would unlock
**with retrieval completely unchanged**:

| Reader | F1 | containment | EM | Cost |
|---|---|---|---|---|
| Hybrid (current) | 0.1821 | 0.2727 | 0.0000 | 4909 s, 406 M params |
| retrieval-only (emit top-1 doc) | 0.1902 | 0.3636 | 0.0000 | <1 s |
| **extractive-span (lexical, no LLM)** | **0.2277** | 0.2364 | 0.0000 | **<1 s, 0 params** |
| oracle-span (emits gold by construction) | 1.0000 | 1.0000 | 1.0000 | — |

*Caveat: the oracle row is tautological — it returns the gold answer by definition, so 1.0 is
not a finding. The meaningful comparison is the three rows above it.*

**1. Replace the generator. Highest impact, already quantified.** A five-line lexical span
extractor scores **F1 0.2277 versus the 406 M-parameter Hybrid's 0.1821** — better on F1, in
under a second instead of 82 minutes, with no model weights. An instruction-tuned reader
(fine-tuned T5/flan-t5) should beat both. This single change is worth more than every
architectural change currently in the repo.

**2. Rebuild the dataset. Required for any valid claim.** 34/55 questions are unanswerable from
the corpus. Two options: (a) restrict the benchmark to the 21 extractable questions and report
the restriction explicitly; (b) build a corpus that actually supports the question types. Until
one is done, *no* system can be ranked, and the published "57.5% improvement" is arithmetically
impossible (F1 0.276 exceeds the 0.187 ceiling).

**3. Report containment alongside F1, and stop using EM.** EM is structurally 0 for any
extractive system and for the current generator. Containment is the honest primary metric here;
it separates a system that *found* the answer from one that *formatted* it well.

**4. Do not invest in retrieval — and delete the reranker.** Recall@1 already equals recall@10,
so better ranking cannot help. The `ContrastiveReranker` is worse than useless: it recomputes
the retriever's own scores with the same encoder and returns the identical ordering on 55/55
questions (§7.5). It costs an extra encode per query and changes nothing. A cross-encoder or a
lexical signal would be a real reranker; the current one is not.

**5. Drop or redefine the CAG ablation.** Without retrieval its containment is 0.0182 — it
cannot work by construction. Either give it a corpus-appropriate task or remove it.

**6. Fix the contrastive selection layer, or remove it.** It costs 2.5× wall clock and does not
improve F1 (p=0.568). Either demonstrate a benefit on a valid benchmark or stop paying for it.

**Expected outcome if 1 + 2 are done:** a benchmark where retrieval is provably sufficient
(20/21 answers at rank 1) and the reader is not a prompt-echo, which is the first configuration
in this repository's history capable of supporting a real claim either way.

---

## 9. Reproducing

```bash
# Lexical baselines (seconds, CPU-only)
python src/run_honest_evaluation.py --output results/verified_tier2.json

# Generator diagnosis (shows the prompt echo)
python src/diagnose_generator.py

# Failure diagnosis: context recall, dead zones, question clusters
python src/diagnose_failures.py

# Ceiling test: what a fixed reader would unlock, retrieval unchanged
python src/ceiling_test.py

# Real ablation (hours per branch on 2 vCPU, no GPU).
# Run this from a checkout of the branch named in --branch: the script now
# refuses to write a results file labelled with a branch it is not measuring.
python src/real_ablation.py --branch main --out results/ablation_main.json

# Dependency-independent checks (standard library + numpy only)
python tools/check_integrity.py

# Loss regression tests (needs requirements-dev.txt, plus torch/transformers)
# The torch-dependent module is skipped at collection time when torch is
# absent, so this command works in a light environment too.
pytest tests/ -q
```

The three scripts that measure the pipeline — `src/real_ablation.py`,
`src/ceiling_test.py` and `src/diagnose_failures.py` — locate the benchmark
through `src/dataset_loader.py` and default to the checkout they live in, so
each of the commands above runs from a clean clone with no environment setup.

### 9.1 What was executed for this revision, and what it produced

Recorded so the commands above are not merely asserted. Run on 2026-10-04 in a
container with **no** scikit-learn, no scipy, and no torch installed.

| Command | Outcome |
|---|---|
| `python src/run_honest_evaluation.py` | Completed. Reproduced the §2 table exactly — F1 0.177143 / EM 0.000000 / containment 0.309091 for both TF-IDF and BM25, and 0.187184 / 0.000000 / 0.381818 for the oracle ceiling. All 110 per-question predictions byte-identical to `results/verified_tier2.json`. |
| `python tools/check_integrity.py` | 3/3 checks pass. Each was separately confirmed to fail when the corresponding defect is reintroduced. |
| `python -m compileall -q src tests tools` | Clean. |
| `python src/real_ablation.py --branch <other-branch>` | Correctly refused: reports the mismatch and exits non-zero. |
| `python src/diagnose_generator.py`, `src/ceiling_test.py`, `src/diagnose_failures.py` | **Not run** — each imports torch at module scope, which is not installed here. Their committed outputs are unchanged by this revision and were not re-measured. |
| `pytest tests/ -q` | **Not run** — pytest, torch and transformers are unavailable here. `tests/test_loss_differentiable.py` is unmodified by this revision; its 7 tests remain unverified by this author. |

This revision therefore adds **no** new scientific result and changes no number
in §1–§8. It repairs the machinery those numbers come from.

#### 9.1.1 Re-execution on 2026-10-26

Run on CPU with numpy, scipy, scikit-learn, nltk, pytest, torch 2.5.1, transformers 4.57.6,
sentence-transformers 3.4.1 and faiss-cpu 1.15.1.

| Command | Outcome |
|---|---|
| `python src/run_honest_evaluation.py --output <scratch>` | Completed. Reproduced the §2 table exactly — F1 0.177143 / EM 0.000000 / containment 0.309091 for both TF-IDF and BM25, and 0.187184 / 0.000000 / 0.381818 for the oracle ceiling. All 110 per-question predictions byte-identical to the committed `results/verified_tier2.json`. The output differed from the committed file in three lines: two `wallclock_sec` timings, and `n_nonzero_diffs`. |
| `python src/ceiling_test.py --output <scratch>` | Completed. Reproduced the §8 table exactly — retrieval-only F1 0.1902 / containment 0.3636, extractive-span F1 0.2277 / containment 0.2364, oracle-span 1.0000, and the Hybrid row 0.1821 / 0.2727 — and the output file was **byte-identical** to the committed `results/ceiling.json`. This script could not run at all before this revision (§9.3, item 0). |
| `python tools/check_integrity.py` | 5/5 checks pass — the three from the previous revision, plus `decoding` and `json`. |
| `pytest tests/ -q` | **60 passed**, 0 skipped. |
| `pytest tests/ -q` against the **pre-revision** sources | **19 failed**, 41 passed. Every failure is one of the defects in §9.3. |
| `python tools/check_integrity.py` against the **pre-revision** sources | **2 of 5 checks failed**: `decoding` and `json`. |
| The GitHub Actions run on the new `main` (SHA `49fd9d0`) | **success**. The job installs numpy, pytest and nltk only, so the 13 torch-dependent tests are skipped at collection: **47 passed, 1 skipped**. The integrity step logged `all 5 checks passed`, and the smoke test reproduced the §2 numbers. |
| `python src/real_ablation.py --branch main ...` | **Not run** — needs a BART-large checkpoint and hours of compute. The provenance and decoding changes in §9.4 are therefore verified by driving the real `generate_candidates` with a tiny BART and by the committed artefacts, but not by a fresh ablation run. |
| `python src/diagnose_failures.py` | **Not run** — it needs the same retriever checkpoint as the ceiling test, and a full pass over the corpus. Its dataset-loading defect is verified directly (§9.3, item 0). |
| `python src/diagnose_generator.py` | **Not run** — imports torch at module scope and is unchanged by this revision. |

This revision adds **no** new scientific result and changes no number in §1–§8. It repairs
machinery those numbers come from, and adds the checks that would have caught the defects it
fixes.

### 9.2 Two defects that made the command above unusable, found by running it

1. **`TFIDFRetriever.top_k` raised `IndexError: invalid index to scalar variable`**
   without scikit-learn. The pure-numpy fallback existed for exactly that case and
   was annotated `# pragma: no cover`, so nothing ever exercised it. The matmul
   already produced one score per document; a trailing `[0]` collapsed that vector
   to a scalar, and the following `sims[i]` then indexed a scalar. The documented
   command could not run on a machine without scikit-learn.
2. **`requirements.txt` was missing `nltk` and `rouge-score`**, both imported at
   module scope by `src/hybrid_rag_cag_system.py`, and `pytest`, which
   CONTRIBUTING.md told contributors to run. A clean
   `pip install -r requirements.txt` therefore produced a checkout whose main
   module could not be imported at all.

`src/real_ablation.py` additionally took `--branch` as an unvalidated label and
required `HYBRID_BRANCH_DIR` to be exported by hand, so the §9 command above did
not run as written and a results file could be labelled with a branch it never
measured. It now locates its own checkout, records the evaluated branch and commit
in the output JSON, and refuses a mismatched label.

### 9.3 Not fixed here, and still true

* `results/verified_tier2.json` contains a bare `NaN`
  (`comparisons.BM25_vs_TFIDF_F1.n_nonzero_diffs`), which is not valid JSON per
  RFC 8259 and is emitted whenever scipy is absent. The committed file therefore
  does not parse under a strict reader. Regenerating it would rewrite a results
  artefact, which is out of scope for a code fix; the generator is left alone so
  the defect stays visible rather than being papered over.
* `compute_bleu` and `compute_meteor` in `src/hybrid_rag_cag_system.py` catch
  bare `except:` and return `0.0`, so a missing NLTK corpus would silently
  report BLEU-4 and METEOR as `0.000` for every example. Unchanged: the module
  needs torch to import, so no test of the change could be run here.
* `tests/test_loss_differentiable.py` is not exercised in CI. It needs torch,
  transformers and a tokenizer download.

**Status as of 2026-10-26.** All three are fixed. The previous revision could not fix
them; the reasons it gave were each a statement about the tooling available at the time, and
that tooling has since been put in place.

0. **Three documented commands could not run at all — fixed.** `src/real_ablation.py`,
   `src/ceiling_test.py` and `src/diagnose_failures.py` each carried a copy of a loader that
   reached into `src/option3_full_scale_evaluation.py` — a file quarantined under
   `retracted/` on 2026-10-13 — and each died with a `FileNotFoundError` before doing any
   work. Two of the three also defaulted to a hard-coded `/workspace/branches/main`, which
   exists in no clone. The benchmark is now located in one place, `src/dataset_loader.py`.
   `src/ceiling_test.py` now runs to completion and reproduces the committed
   `results/ceiling.json` byte-for-byte.
1. **The bare `NaN` — fixed.** Two separate faults were behind it. The writer emitted
   `NaN` where RFC 8259 has no literal, and the *value* was wrong in a way that mattered:
   the count of non-zero paired differences does not depend on scipy and was exactly
   determinate, so reporting it as `NaN` discarded a known number. `wilcoxon()` now always
   reports the true count, the writer replaces any non-finite float with `null`, and
   `json.dump(..., allow_nan=False)` makes a regression an error rather than a silently
   invalid file. `results/verified_tier2.json` was regenerated: every measurement in it is
   byte-identical to the committed file, and the only differences are two `wallclock_sec`
   timings and `n_nonzero_diffs`, which is now `0`. A new integrity check (`json`) fails if
   any artefact under `results/` stops parsing under a strict reader.
2. **The bare `except:` — fixed.** The metrics moved to `src/generation_metrics.py`, where
   an unavailable metric raises `MetricUnavailable` instead of returning `0.0`, and
   `MetricsCalculator.calculate_all_metrics` reports such a metric as `null` with the reason
   attached — so "not computed" and "scored zero" are different facts in the output. The
   import-time `nltk.download('punkt', quiet=True)` is gone: it made importing the module a
   network operation, hid the failure when there was no network, and since NLTK 3.8.2 did
   not even fetch what the tokenizer asked for (`punkt_tab`, not `punkt`). The metrics now
   fetch what they need when they need it, and say so when they cannot.
3. **The suite not in CI — fixed.** `tests/conftest.py` skips the torch-dependent module at
   *collection* time when torch is absent, so `pytest tests/ -q` — the command the README
   already documents — works in a light environment instead of failing to collect. CI now
   installs pytest and runs the suite. The heavy module still needs torch, transformers and
   a tokenizer download; that remains a separate, heavier job, and the workflow says so.

### 9.4 The ablation's decoding provenance was wrong for two of three arms

**Found 2026-10-26. This is a finding about the machinery, not a new measurement.**

Every ablation artefact in `results/ablation/` records the decoding configuration as a
hand-written string:

```json
"decoding": "greedy, num_beams=1, do_sample=False"
```

That string is false for the CAG and Hybrid arms. `HybridGenerator.generate_candidates`
produces a panel of `num_candidates` answers in up to two passes: a beam-search pass, and —
when the beam pass did not already fill the panel — a nucleus-sampling pass with
`do_sample=True`, `top_p=0.9` and `temperature=0.7`. The RAG arm asks for one candidate and
is genuinely greedy. The CAG and Hybrid arms ask for five, so both of them sample. Nothing
seeded the sampling, so neither of those two arms was reproducible.

The committed artefacts carry the evidence. Comparing the per-question predictions of the
four branch runs against `main`:

| Arm | Predictions differing from `main` (of 55) |
|---|---|
| RAG | 0, 0, 0 |
| CAG | 0, 0, 0 |
| Hybrid | 5, 5, 4 |

Under the recorded "greedy" description, all three arms would have been bit-identical. The
Hybrid arm is not, because it samples. RAG and CAG are bit-identical here because the
candidates that win their selection happen to be the deterministic ones — which is luck, not
a guarantee.

**What changed.** The decoding configuration now lives in one place, `src/decoding_policy.py`.
`HybridGenerator` *executes* that policy and the ablation harness *records* it, so the
description in a results file cannot drift away from the code that produced the numbers; an
integrity check (`decoding`) fails if the generator ever passes a decoding parameter as a
literal again. The harness also seeds the random number generator, deriving the seed for each
question from the question text, so a run is reproducible and a run resumed from a checkpoint
reproduces a fresh one. The false `decoding` string has been replaced by a per-arm,
code-derived description.

The refactor was checked against the code it replaced by driving the real
`HybridGenerator.generate_candidates` with a tiny randomly-initialised BART and recording the
keyword arguments of every `model.generate` call. The one-candidate panel makes one call
(`num_beams=1, num_return_sequences=1, do_sample=False`); the five-candidate panel makes two
— the beam pass and a sampling pass (`do_sample=True, top_p=0.9, temperature=0.7`) — exactly as
before. The candidates produced under three fixed seeds were **identical** before and after the
change, so the measurement did not move.

**What this does not cover.** The ablation was not re-run: it needs torch, transformers, a
sentence-transformers checkpoint, a BART-large checkpoint and hours of compute, none of which
were available. The numbers in §6.2 and §6.4 are therefore the record of the 2026-09-22 to
2026-09-30 runs, produced before the seed existed. A re-run under the current code will not
necessarily reproduce them exactly, and the committed artefacts keep the description they were
written with. No number in §1–§8 was changed by this revision.

## 10. Still not fixed

- **The retriever is frozen.** No contrastive retriever training exists; "bi-encoder with
  contrastive learning" remains an unsupported claim.
- **No training run was performed.** The loss is verified differentiable; the model was not
  trained and no post-training metric is reported.
- **The generator cannot answer questions** (§7.7). This is the dominant in-pipeline limitation.
- **The 55-question dataset is unfit for comparison** (§2.1, §7.2): 34/55 answers are absent
  from the corpus, capping any system at F1 0.187. Retrieval itself is already perfect
  (recall@1 = recall@10 = 38.2%), so this is a corpus defect, not a retriever defect.
- **`improve/real-model` was not built on** — it deletes `docs/METHODS.md`, the most honest
  document here, and duplicates work done on this branch. Reconcile manually rather than merge.


---

## 11. Benchmark repair, option A: the restricted answerable set (2026-11-16)

Section 10 records that the 55-question dataset is unfit for comparison because 34 of its 55
gold answers appear in no corpus document. The README's "What I would do next" item 2 lists two
repairs: rebuild the corpus, or **restrict to the 21 answerable questions and say so
explicitly**. This section implements the second repair — as a re-analysis of committed
measured data, not a new experiment.

Reproduce: `python src/restricted_answerable_eval.py` → `results/restricted_answerable.json`

**Provenance and integrity.** No model was loaded and no question was re-run
(`new_model_runs: 0` in the artefact). Per-question F1/EM/containment come from
`results/ablation/ablation_main.json` (the 2026-09 real runs); the answerable set comes from
`results/diagnosis.json` (`found_at` non-null, i.e. the gold answer appears in a retrieved
document — recall@10 equals corpus coverage, so this is exactly the 21 extractable questions).
Before restricting, the script recomputes the full-set arm aggregates from the per-question
records and requires an exact match (tolerance 1e-12) with the committed arm-level numbers;
`tests/test_restricted_answerable.py` re-checks this independently, checks the artefact
reproduces, and checks the figure regenerates byte-for-byte.

**Table 11.1 — Per-arm metrics, restricted to the 21 answerable questions** (full-set n = 55
values from §6.2 shown for comparison; re-aggregation of the committed per-question
measurements, no new runs).

| Arm | F1 (n=55) | F1 (n=21) | Containment (n=55) | Containment (n=21) | EM (both) |
|---|---|---|---|---|---|
| RAG | 0.1892 | 0.1095 | 0.3273 | 0.8571 | 0.0000 |
| CAG | 0.1705 | 0.0571 | 0.0182 | 0.0476 | 0.0000 |
| Hybrid | 0.1821 | 0.0882 | 0.2727 | 0.7143 | 0.0000 |

**Table 11.2 — Paired comparisons on the restricted set** (percentile bootstrap 95% CI,
n_boot = 10,000, seed 0; two-sided Wilcoxon; same five comparisons as §6.4).

| Comparison | Metric | Mean Δ | Bootstrap 95% CI | Wilcoxon *p* | Verdict |
|---|---|---|---|---|---|
| Hybrid − RAG | F1 | −0.0214 | [−0.0475, +0.0065] | 0.195 | not significant |
| Hybrid − CAG | F1 | +0.0310 | [−0.0175, +0.0761] | 0.267 | not significant |
| RAG − CAG | F1 | +0.0524 | [+0.0151, +0.0876] | 0.016 | **significant** |
| Hybrid − CAG | containment | +0.6667 | [+0.4762, +0.8571] | 0.0002 | **significant** |
| RAG − CAG | containment | +0.8095 | [+0.6190, +0.9524] | <0.0001 | **significant** |

**Figure 11.1 — Full set vs answerable subset, per arm.**
[`../docs/figures/restricted_answerable_comparison.svg`](../docs/figures/restricted_answerable_comparison.svg)
(regenerate: `python tools/make_restricted_figure.py`). Solid bars: full set (n = 55). Hatched
bars: answerable subset (n = 21). Containment rises sharply on the restricted set because the
unanswerable questions — where no system can contain the gold answer — are removed; F1 falls
because the answerable questions have short gold answers while the systems emit whole
sentences (the token-F1 ceiling of §7.6 binds harder).

**What changes, and what does not.** The headline result is **robust to the restriction**: on
the 21 questions the benchmark can actually adjudicate, the Hybrid arm still does not beat
plain RAG on F1 (−0.0214, *p* = 0.195, CI includes zero), and still costs 2.5× the wall clock.
One comparison strengthens: RAG now beats CAG on F1 significantly (*p* = 0.016), which was
borderline on the full set. The absolute F1 values are lower and containment values higher on
the restricted set — a subset composition effect, not a change in any system's behaviour; the
per-question records are untouched.

**Caveats.** (1) n = 21 is small; the CIs are wide. (2) The restricted set over-weights easy
and medium questions (10 easy, 10 medium, 1 hard, 0 very_hard), so it is *not* a representative
sample of the original benchmark's intent — it is the subset on which the benchmark is valid.
(3) The full repair (option B: corpus rebuild plus a seeded re-run of all three arms) remains
open and is tracked as issue #5; until it lands, Table 11.2 is the only defensible basis for
any ranking claim, and the claim it supports is still the negative one.


---

## 12. Reader reform: an instruction-tuned reader, re-measured (2026-11-16)

Section 7.7 measured that the 2026-09 reader (`facebook/bart-large`) cannot answer questions —
it echoes the prompt. Section 8 measured that the reader is the binding constraint. This
section records the reform: **the same three arms, same retrieval stack, same prompts, same
decoding policy, same metrics, same statistics — with the reader swapped for
`google/flan-t5-small`, an instruction-tuned model.** The design and the success criterion
were pre-registered as issue #7 before the run.

Reproduce: `python src/instruct_reader_ablation.py` → `results/instruct_reader_ablation.json`
(checkpointed per question; seeded via `question_seed(0, arm, question)`; a resumed run
reproduces a fresh run exactly — verified on overlapping questions). Run on CPU, 2 vCPU, 3 GB
RAM, 266 s wall clock for all three arms × 55 questions.

**Table 12.1 — Per-arm metrics with the flan-t5-small reader, restricted 21-answerable set**
(the BART columns repeat §11 Table 11.1 for contrast).

| Arm | F1 (BART) | F1 (flan) | Containment (BART) | Containment (flan) | EM (BART) | EM (flan) |
|---|---|---|---|---|---|---|
| RAG | 0.1095 | 0.8122 | 0.8571 | 0.7619 | 0.0000 | 0.7143 |
| CAG | 0.0571 | 0.2095 | 0.0476 | 0.0952 | 0.0000 | 0.0952 |
| Hybrid | 0.0882 | 0.7896 | 0.7143 | 0.8095 | 0.0000 | 0.7143 |

**Table 12.2 — Paired comparisons with the flan reader, restricted set** (percentile bootstrap
95% CI, n_boot = 10,000, seed 0; two-sided Wilcoxon, `n/a` when fewer than 6 non-zero
differences).

| Comparison | Metric | Mean Δ | Bootstrap 95% CI | Wilcoxon *p* | Verdict |
|---|---|---|---|---|---|
| Hybrid − RAG | F1 | −0.0226 | [−0.1327, +0.0490] | n/a (3 non-zero) | not significant |
| Hybrid − CAG | F1 | +0.5800 | [+0.3853, +0.7698] | 0.0003 | **significant** |
| RAG − CAG | F1 | +0.6026 | [+0.3926, +0.7984] | 0.0004 | **significant** |
| Hybrid − RAG | containment | +0.0476 | [+0.0000, +0.1429] | n/a (1 non-zero) | not significant |
| Hybrid − CAG | containment | +0.7143 | [+0.5238, +0.9048] | 0.0001 | **significant** |
| RAG − CAG | containment | +0.6667 | [+0.4286, +0.9048] | <0.0001 | **significant** |

**Figure 12.1 — Reader reform on the answerable subset.**
[`../docs/figures/reader_reform_comparison.svg`](../docs/figures/reader_reform_comparison.svg)
(regenerate: `python tools/make_reader_reform_figure.py`). Solid bars: BART-large reader
(2026-09). Hatched bars: flan-t5-small reader (2026-11). Every arm improves by 0.5–0.7 F1 with
the instruction-tuned reader; the RAG-vs-Hybrid gap stays within noise in both eras.

**What the reform fixed, measured.** The reader was the bottleneck, exactly as §7.7/§8 said:
with an instruction-tuned reader, restricted-set EM goes 0.0000 → 0.7143 and F1 goes ~0.09 →
~0.80. CAG (no retrieval) also improves but remains far below the retrieval arms — the corpus
matters, as expected.

**What the reform did not fix, measured.** The pre-registered success criterion — Hybrid beats
RAG on restricted-set F1 with a bootstrap CI excluding zero — was **not met**. Hybrid−RAG F1
Δ = −0.0226, CI [−0.1327, +0.0490], only 3 of 21 questions with any difference. The
multi-candidate + contrastive-selection machinery still shows no measurable benefit over a
single greedy decode, now with a reader that actually answers. Containment favours Hybrid
(+0.0476) but with 1 non-zero difference no test applies; the CI includes zero. This is the
second independent measurement (different reader, restricted set) finding the same thing:
**the extra machinery does not pay for itself.**

**Containment caveat.** BART-RAG's restricted containment (0.8571) exceeds flan-RAG's (0.7619)
without being better: BART echoed the prompt and context verbatim, so when the gold span was in
the context it appeared in the "answer" too. Containment rewards verbosity; with a reader that
answers concisely, containment and EM now agree. Do not read the containment dip as a
regression.

**New failure mode, measured.** On "What is the capital of France?", retrieval returns the
Paris document at rank 1, the reader answers "Paris" correctly from that document alone, and
answers "Tokyo" from the joined top-5 context — context dilution: the top-5 join names three
capitals, and a 60 M-parameter reader picks the wrong one. The multi-document context that the
Hybrid design depends on can itself cost answers with small readers.

**Full-set numbers** (n = 55, includes the 34 unanswerable questions; reported for the record,
not for claims): RAG F1 0.3576 / EM 0.2727, CAG F1 0.1862 / EM 0.0364, Hybrid F1 0.3886 /
EM 0.2727.

**What was NOT run.** Larger readers (flan-t5-base and up) were not run — the run budget was 3
GB RAM / 2 vCPU. The corpus is still the defective one (§10); issue #5 (rebuild + full seeded
re-run) remains open. The 2026-09 BART numbers are unchanged and remain the record of that
reader.

## 13. Benchmark-validity gate and verification record (2026-11-21)

The repair gate for issue #5 now exists: `src/benchmark_validity.py` (library) and
`tools/check_benchmark_validity.py` (CLI) measure whether every question in a benchmark is
answerable from its corpus — the exact defect §7 measured — and exit non-zero unless the
benchmark passes a declared threshold (default: 100% answerable overall and per question
type, the strict reading of issue #5; a declared subset of types is accommodated with
`--no-require-all-types --min-answerable F`). The normalisation is pinned by test to agree
with `diagnose_failures.normalize`, so the gate measures the same quantity as the diagnosis
it gates. The gate's purpose is the rebuild: run it on a candidate corpus/question set
*before* spending GPU hours on the seeded ablation re-run.

**Measured on the committed benchmark** (`python tools/check_benchmark_validity.py` →
`results/benchmark_validity.json`; `new_model_runs: 0`; source-artefact SHA-256 in the
report): 21/55 answerable (38.2%); by difficulty easy 10/10, medium 10/10, hard 1/15,
very_hard 0/20 — reproducing §7 exactly. Verdict: FAIL under the strict gate, as expected;
that failure is the defect issue #5 tracks. Twelve tests in
`tests/test_benchmark_validity.py` pin the counts, the gate boundary behaviour, the CLI exit
codes, and the committed report to recomputation.

**Executed 2026-11-21** (light environment: numpy, scikit-learn, scipy, pytest, nltk; no
torch, no network):

| Check | Outcome |
|---|---|
| `pytest tests/ -q` | 71 passed, 1 skipped (the torch-dependent module skips at collection) |
| `tools/check_integrity.py` | 4/5 ok; `provenance` fails only because a tarball checkout has no `.git`, so `git_provenance()` can return no SHA — verified to be the download format, not a code defect; it passes in a real clone and in CI |
| `tools/check_benchmark_validity.py` | FAIL on the committed benchmark, with the measured 21/55 — the expected verdict (see above) |
| `docs/RESULTS.md` | added: the paper-style results section; every number in it is quoted from §§2–12, nothing new estimated |

**What was NOT run.** Anything requiring torch, a model checkpoint, or the network. Issue
#5's corpus rebuild and seeded ablation re-run remain deferred: they require GPU-scale
compute and a corpus-construction decision by the scientific owner. No claims about the
repaired benchmark are made.

## 14. Verification record (2026-12-01)

Independent re-verification on a fresh codeload tarball of `68d0309` — the head is
unchanged since the 2026-11-26 repaired-run-scaffold commits, and the open issue set is
still exactly {#5}, so this run was verification-only. Environment: Python 3.12.12,
pytest 9.2.0, numpy 2.2.5, pandas 2.3.2, scikit-learn 1.7.2, scipy 1.16.2,
matplotlib 3.10.3, nltk 3.10.4; no torch, no transformers, no network-fetched data.

| Check | Outcome |
|---|---|
| `pytest tests/ -q` | 78 passed, 1 skipped — the same count as the 2026-11-26 record at the same commit; the single skip is the transformers-dependent `test_metrics_calculator.py` module at collection. (In the same sandbox without nltk installed: 71 passed, 2 skipped — the same 71 base tests; the skip count is a function of installed optional deps, not a regression.) |
| `tools/check_integrity.py` | 4/5 ok; `provenance` fails only because a tarball checkout has no `.git` — the known download-format artefact documented in §13; it passes in a real clone and in CI |
| `tools/check_benchmark_validity.py` | exit 1, VERDICT FAIL: 21/55 answerable (38.2%); easy 10/10, medium 10/10, hard 1/15, very_hard 0/20 — reproduces the §7 diagnosis and the committed `results/benchmark_validity.json` (SHA-256 `59e8d0a8…`) exactly; the latter equality is also pinned by `tests/test_benchmark_validity.py` |
| Figure determinism | `tools/make_reader_reform_figure.py` and `tools/make_restricted_figure.py` regenerate `docs/figures/reader_reform_comparison.svg` (SHA-256 `02e0495d…`) and `docs/figures/restricted_answerable_comparison.svg` (SHA-256 `2b943a0c…`) byte-identically |

**What was NOT run.** Anything requiring torch/transformers, a model checkpoint, GPU-scale
compute, or network-fetched data. Issue #5 is unchanged: the corpus rebuild (owner
corpus-construction decision) and the seeded ablation re-run (GPU-scale) remain deferred,
the pre-registered repaired-benchmark tables in
`docs/BENCHMARK_REBUILD_PREREGISTRATION.md` remain intentionally empty, and no ranking
claim about a repaired benchmark is made anywhere in this repository. No numbers were
measured, simulated, or estimated by this verification run — every figure above is
quoted from committed artefacts or their byte-exact recomputation.

## 15. Verification record (2026-12-25)

Independent re-verification on a fresh `git clone` of `81174aa` — the head is unchanged
since the 2026-12-05 figure-guard/corpus-options commit, and the open issue set is still
exactly {#5}, so this run was verification-only. Environment: Python 3.12.12,
pytest 9.2.0, numpy 2.2.5, pandas 2.3.2, scikit-learn 1.7.2, scipy 1.16.2,
matplotlib 3.10.3, nltk 3.10.4; no torch, no transformers, no network-fetched data.

| Check | Outcome |
|---|---|
| `python -m compileall -q src tests tools` | clean |
| `pytest tests/ -q` | 83 passed, 1 skipped — the same count as the 2026-12-05 record at the same commit; the single skip is the transformers-dependent `test_metrics_calculator.py` module at collection |
| `tools/check_integrity.py` | 5/5 ok in this real clone (the §13/§14 tarball-no-`.git` provenance artefact does not apply to a clone) |
| `tools/check_benchmark_validity.py` | exit 1, VERDICT FAIL: 21/55 answerable (38.2%); easy 10/10, medium 10/10, hard 1/15, very_hard 0/20 — reproduces the §7 diagnosis and the committed `results/benchmark_validity.json` exactly; the gate still correctly refuses the committed benchmark, which is the defect issue #5 tracks |
| Figure determinism | `tools/make_restricted_figure.py` and `tools/make_reader_reform_figure.py` regenerate `docs/figures/restricted_answerable_comparison.svg` (SHA-256 `2b943a0c…`) and `docs/figures/reader_reform_comparison.svg` (SHA-256 `02e0495d…`) byte-identically in a scratch copy of the tree |

**What was NOT run.** Anything requiring torch/transformers, a model checkpoint,
GPU-scale compute, or network-fetched data. Issue #5 is unchanged: the corpus rebuild
(owner corpus-construction decision, scoped as options A–E in
`docs/CORPUS_CONSTRUCTION_OPTIONS.md`) and the seeded ablation re-run (GPU-scale)
remain deferred, the pre-registered repaired-benchmark tables in
`docs/BENCHMARK_REBUILD_PREREGISTRATION.md` remain intentionally empty, and no ranking
claim about a repaired benchmark is made anywhere in this repository. No numbers were
measured, simulated, or estimated by this verification run — every figure above is
quoted from committed artefacts or their byte-exact recomputation.

## 16. Verification record (2026-12-30)

Independent re-verification on a fresh `git clone` of `1bb6db5` — the head moved since
the 2026-12-25 record by two docs-only owner commits (`97662df` restructures the README
into the four named paper sections; `1bb6db5` re-synchronises `docs/PROJECT.md` with the
live tracker), and the open issue set is now {#5, #8}, with #8 explicitly dependent on #5
by its own text, so this run was verification-only. Environment: Python 3.12.12,
pytest 9.2.0, numpy 2.2.5, pandas 2.3.2, scikit-learn 1.7.2, scipy 1.16.2,
matplotlib 3.10.3, nltk 3.10.4; no torch, no transformers, no network-fetched data.

| Check | Outcome |
|---|---|
| `python -m compileall -q .` | clean |
| `pytest tests/ -q` | 83 passed, 1 skipped — the same count as the 2026-12-05 and 2026-12-25 records; the single skip is again the transformers-dependent `test_metrics_calculator.py` module at collection (without `nltk` installed the count is 76 passed / 2 skipped, an environment artefact, not a code change — `tests/`, `src/`, and `tools/` are byte-identical between `d93388b` and `1bb6db5`) |
| `tools/check_integrity.py` | 5/5 ok in this real clone |
| `tools/check_benchmark_validity.py` | exit 1, VERDICT FAIL: 21/55 answerable (38.2%); easy 10/10, medium 10/10, hard 1/15, very_hard 0/20 — reproduces the §7 diagnosis and the committed `results/benchmark_validity.json` exactly; the gate still correctly refuses the committed benchmark, which is the defect issue #5 tracks |
| Figure determinism | `tools/make_restricted_figure.py` and `tools/make_reader_reform_figure.py` regenerate `docs/figures/restricted_answerable_comparison.svg` (SHA-256 `2b943a0c…`) and `docs/figures/reader_reform_comparison.svg` (SHA-256 `02e0495d…`) byte-identically in a scratch copy of the tree |

**What was NOT run.** Anything requiring torch/transformers, a model checkpoint,
GPU-scale compute, or network-fetched data. Issues #5 and #8 are unchanged: #5's corpus
rebuild (owner corpus-construction decision, scoped as options A–E in
`docs/CORPUS_CONSTRUCTION_OPTIONS.md`) and seeded ablation re-run (GPU-scale) remain
deferred, and #8's backlog re-filing is gated on #5 by its own text ("benchmark-gated
expansion cards filed before #5 would be unstartable by construction"). The
pre-registered repaired-benchmark tables in `docs/BENCHMARK_REBUILD_PREREGISTRATION.md`
remain intentionally empty, and no ranking claim about a repaired benchmark is made
anywhere in this repository. No numbers were measured, simulated, or estimated by this
verification run — every figure above is quoted from committed artefacts or their
byte-exact recomputation.