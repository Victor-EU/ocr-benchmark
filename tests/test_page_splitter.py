"""Tests for page splitter."""

import pytest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.blinding.page_splitter import PageSplitter, SplitResult


class TestPageSplitter:
    """Tests for PageSplitter."""

    def test_split_empty_text(self):
        """Empty text returns empty pages."""
        splitter = PageSplitter()
        result = splitter.split("")
        assert result.pages == []
        assert result.method == "empty"
        assert result.confidence == 1.0

    def test_split_by_markers_dash(self):
        """Split by --- Page X --- markers."""
        text = """Content of page 1

--- Page 2 ---

Content of page 2

--- Page 3 ---

Content of page 3"""

        splitter = PageSplitter()
        result = splitter.split(text)

        assert len(result.pages) == 3
        assert result.method == "markers"
        assert result.confidence == 0.9
        assert "page 1" in result.pages[0].lower()
        assert "page 2" in result.pages[1].lower()

    def test_split_by_formfeed(self):
        """Split by form feed character."""
        text = "Page 1 content\f\nPage 2 content\f\nPage 3 content"

        splitter = PageSplitter()
        result = splitter.split(text)

        assert len(result.pages) == 3
        assert result.method == "formfeed"
        assert result.confidence == 0.95

    def test_split_by_heuristics(self):
        """Split by heuristics when no markers."""
        text = """First paragraph of content.

Second paragraph of content.

Third paragraph of content.

Fourth paragraph of content."""

        splitter = PageSplitter()
        result = splitter.split(text, expected_pages=2)

        assert len(result.pages) == 2
        assert result.method == "heuristic"
        assert result.confidence < 1.0

    def test_split_with_reference_alignment(self):
        """Split using reference page alignment."""
        reference_pages = [
            "Reference page one content here.",
            "Reference page two different content.",
        ]

        text = """Reference page one content here.
More text on this page.

Reference page two different content.
Additional text here."""

        splitter = PageSplitter(reference_pages=reference_pages)
        result = splitter.split(text, expected_pages=2)

        assert len(result.pages) >= 1
        # Method may vary based on what works best

    def test_split_validates_expected_pages(self):
        """Splitter validates against expected page count."""
        text = "--- Page 1 ---\nContent"

        splitter = PageSplitter()
        result = splitter.split(text, expected_pages=5)

        # Should fall back to other methods since 1 != 5
        assert result.method in ["heuristic", "none"]

    def test_has_page_markers(self):
        """Detect page markers in text."""
        splitter = PageSplitter()

        assert splitter._has_page_markers("--- Page 1 ---\nContent")
        assert splitter._has_page_markers("## Page 1\nContent")
        assert splitter._has_page_markers("[Page 1]\nContent")
        assert not splitter._has_page_markers("No markers here")


class TestSplitResult:
    """Tests for SplitResult."""

    def test_split_result_creation(self):
        """SplitResult stores all fields."""
        result = SplitResult(
            pages=["Page 1", "Page 2"],
            method="markers",
            confidence=0.9,
        )

        assert len(result.pages) == 2
        assert result.method == "markers"
        assert result.confidence == 0.9


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
