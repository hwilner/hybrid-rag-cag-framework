# Project Board — Hybrid RAG-CAG Framework

In-repo mirror of the repository's live issue tracker. Every issue is mapped to
its status and dependencies so newcomers can see at a glance what is ready to
pick up. The scientific context for why the tracker looks the way it does is in
[`INTEGRITY.md`](INTEGRITY.md) (the 2026-09-29 retraction) and
[`RESULTS.md`](RESULTS.md) (what the measurements show).

**How to read this:** cards marked **Done** landed with their code, tests, and
documentation and are closed on the tracker. The one **Open** card is deferred
by decision, not forgotten — its prerequisites are stated in its body.

## Live tracker (as of 2026-12-29)

| Issue | Title | Size | Status | Depends on |
|---|---|---|---|---|
| #1 | Locate the Tier-2 benchmark in one place so the measurement scripts run | S | Done (closed 2026-10-26) | none |
| #2 | Derive the ablation's decoding provenance from the code | S | Done (closed 2026-10-26) | none |
| #3 | Keep an unavailable metric and an undefined number distinguishable from zero | S | Done (closed 2026-10-26) | none |
| #4 | Benchmark repair (option A): restricted 21-answerable-question re-analysis from committed measured data | S | Done (closed 2026-11-16) | committed measured artefacts only — no new model runs |
| #6 | Captioned results + figure + regression tests for the restricted-set re-analysis | S | Done (closed 2026-11-16) | #4 |
| #7 | Reader reform: instruction-tuned flan-t5 reader, re-measured three-arm comparison (pre-registered) | M | Done (closed 2026-11-16) | #4 (the restricted set it re-measured on) |
| #5 | Deferred: full benchmark repair (corpus rebuild + seeded ablation re-run) | L | **Open — deferred** | owner decision on corpus construction ([`CORPUS_CONSTRUCTION_OPTIONS.md`](CORPUS_CONSTRUCTION_OPTIONS.md)), then GPU-scale compute; acceptance gate `tools/check_benchmark_validity.py` and seeded wrapper `tools/run_repaired_ablation.py` already exist; analysis pre-registered in [`BENCHMARK_REBUILD_PREREGISTRATION.md`](BENCHMARK_REBUILD_PREREGISTRATION.md) |
| #8 | Re-file the archived expansion backlog (ROADMAP phases 1–5) as atomic task cards | S | **Open — tracker card** | #5 |

**Ready to pick up:** nothing new. The open cards are gated: #5 on an owner
decision and GPU-scale compute, #8 on #5. Neither is a starter task.

## Archived: the pre-2026-10-26 expansion backlog

An earlier revision of this file mirrored a five-phase expansion backlog
(cards numbered #6–#24 on a former project board: `src/fusion.py`,
`src/grader.py`, `src/graph_index.py`, `src/agent.py`, `src/cache_path.py`,
`src/critique.py`, `src/router.py`, plus integration and benchmark cards).
Those issue numbers no longer exist on this tracker — the current tracker's
#1–#7 are the integrity and re-analysis cards above, and no live issue covered
the expansion modules until #8 was filed.

The expansion work itself is not cancelled; it is scoped in
[`ROADMAP.md`](ROADMAP.md) phases 1–5 (each phase names its module, paradigm
papers, expected failure mode, and acceptance test). It will be re-filed as
fresh atomic task cards — with sizes, acceptance criteria, boundaries, and
dependency notes — once the benchmark repair (#5) lands, because every
ranking claim in this repository is gated on a valid benchmark. That re-filing
is tracked as issue #8.

## Rules

- Every code card must ship with tests (`pytest` passes) and work on
  synthetic or committed data first — no card requires external datasets or
  API keys to start.
- Report honest negative results; never silently drop a failing configuration.
- Pre-register the metric and significance test before any benchmark re-run
  (see [`METHODS.md`](METHODS.md)).

---

**Synchronization rule:** issue bodies and native parent/sub-issue
relationships on the tracker remain authoritative for scope, acceptance
criteria, boundaries, and dependencies. Keep this file synchronized when an
issue is added, closed, split, or materially reclassified; do not delete or
replace an assigned issue during backlog maintenance.
