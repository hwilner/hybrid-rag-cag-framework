"""Guard the paper results section's figure captions and links.

The repository's measured figures are part of the paper record, not optional
decoration: a caption is where a figure says what was measured, and a broken
image path makes the caption unattached. These tests keep ``docs/RESULTS.md``
from citing a figure without embedding it, and keep every Markdown image in
``docs/`` pointing at a real file in the checkout.
"""

import os
import re
import xml.etree.ElementTree as ET

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(REPO_ROOT, "docs")
RESULTS_DOC = os.path.join(DOCS_DIR, "RESULTS.md")

RESULT_FIGURES = {
    "Figure R1": "restricted_answerable_comparison.svg",
    "Figure R2": "reader_reform_comparison.svg",
}

IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def _read(path):
    """Return UTF-8 text for ``path``."""
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def test_result_figures_are_embedded_with_captions():
    """Each measured result figure must be embedded and captioned in RESULTS."""
    text = _read(RESULTS_DOC)
    for label, filename in RESULT_FIGURES.items():
        image = f"](figures/{filename})"
        caption = f"*{label}:"
        assert image in text, f"{filename} is not embedded in docs/RESULTS.md"
        assert caption in text, f"{label} has no caption in docs/RESULTS.md"
        assert text.index(image) < text.index(caption), (
            f"{label} caption must follow its embedded figure"
        )


def test_markdown_images_in_docs_resolve_to_files():
    """Every local Markdown image under docs/ must resolve to a real file."""
    checked = 0
    for entry in sorted(os.listdir(DOCS_DIR)):
        if not entry.endswith(".md"):
            continue
        path = os.path.join(DOCS_DIR, entry)
        for alt, target in IMAGE_RE.findall(_read(path)):
            if target.startswith(("http://", "https://")):
                continue
            assert alt.strip(), f"image in {entry} has empty alt text: {target}"
            resolved = os.path.normpath(os.path.join(DOCS_DIR, target))
            assert os.path.exists(resolved), (
                f"image link in {entry} does not resolve: {target}"
            )
            checked += 1
    assert checked >= len(RESULT_FIGURES)


def test_result_figure_svgs_are_parseable_and_sized():
    """The committed result figures must be well-formed sized SVG documents."""
    for filename in RESULT_FIGURES.values():
        path = os.path.join(DOCS_DIR, "figures", filename)
        root = ET.parse(path).getroot()
        assert root.tag.endswith("svg")
        assert int(root.attrib["width"]) > 0
        assert int(root.attrib["height"]) > 0
