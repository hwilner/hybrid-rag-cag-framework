"""Integrity guards for the issue #5 repaired-benchmark scaffold.

The pre-registered Tables P1-P3 are intentionally empty. With this
repository's retraction history, an empty placeholder becoming a number
without a committed measured artefact is exactly the failure mode the tests
exist to catch. While ``results/repaired_ablation_main.json`` is absent, the
placeholders must remain dashes and the paper docs must keep saying that no
repaired-benchmark result exists. Once the artefact exists, this test fails
until the placeholders are replaced from it.
"""

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREREG = os.path.join(REPO_ROOT, "docs", "BENCHMARK_REBUILD_PREREGISTRATION.md")
RESULTS_DOC = os.path.join(REPO_ROOT, "docs", "RESULTS.md")
ARTEFACT = os.path.join(REPO_ROOT, "results", "repaired_ablation_main.json")

NO_RESULT_SENTENCE = "no repaired-benchmark result exists"


def _read(path):
    """Return UTF-8 text for ``path``."""
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _rows_between(text, start_marker, end_marker):
    """Return Markdown table rows between two markers, excluding separators."""
    start = text.index(start_marker)
    end = text.index(end_marker, start)
    rows = []
    for line in text[start:end].splitlines():
        if not line.startswith("|") or set(line) <= {"|", "-", " ", ":"}:
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        rows.append(cells)
    return rows[1:]  # drop the header row


def _placeholder_cells():
    """Extract the placeholder table cells from the pre-registration."""
    text = _read(PREREG)
    table_p1 = _rows_between(text, "**Table P1", "**Table P2")
    table_p2 = _rows_between(text, "**Table P2", "**Table P3")
    table_p3 = _rows_between(text, "**Table P3", "**Figure P1")
    return table_p1, table_p2, table_p3


def _placeholders_are_empty():
    """True when every non-label placeholder cell is still an em dash."""
    table_p1, table_p2, table_p3 = _placeholder_cells()
    if len(table_p1) != 1 or any(cell != "—" for cell in table_p1[0]):
        return False
    if [row[0] for row in table_p2] != ["RAG", "CAG", "Hybrid"]:
        return False
    if any(cell != "—" for row in table_p2 for cell in row[1:]):
        return False
    expected = [
        ("Hybrid − RAG", "F1"),
        ("Hybrid − CAG", "F1"),
        ("RAG − CAG", "F1"),
        ("Hybrid − RAG", "containment"),
        ("Hybrid − CAG", "containment"),
        ("RAG − CAG", "containment"),
    ]
    if [tuple(row[:2]) for row in table_p3] != expected:
        return False
    return all(cell == "—" for row in table_p3 for cell in row[2:])


def test_placeholders_match_repaired_artefact_absence():
    """Empty placeholders and artefact absence must agree, in both directions."""
    artefact_exists = os.path.exists(ARTEFACT)
    if artefact_exists:
        assert not _placeholders_are_empty(), (
            "results/repaired_ablation_main.json exists, but the "
            "pre-registered placeholder tables are still empty"
        )
    else:
        assert _placeholders_are_empty(), (
            "the repaired-benchmark placeholders changed without a "
            "committed repaired_ablation_main.json artefact"
        )


def test_paper_results_keep_the_no_result_sentence_until_repair():
    """The paper results section must not imply a repaired result early."""
    if os.path.exists(ARTEFACT):
        return
    assert NO_RESULT_SENTENCE in _read(RESULTS_DOC)
