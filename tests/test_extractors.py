"""Tests for extractors."""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.extractors.base import BaseExtractor
from src.extractors.registry import ExtractorRegistry
from src.extractors.pymupdf_extractor import PyMuPDFExtractor
from src.models.extraction import FullExtractionResult, PageExtraction


class TestBaseExtractor:
    """Tests for BaseExtractor."""

    def test_base_extractor_is_abstract(self):
        """BaseExtractor cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseExtractor()

    def test_extractor_metadata(self):
        """Extractor should have metadata."""
        extractor = PyMuPDFExtractor()
        assert extractor.EXTRACTOR_ID == "E01"
        assert extractor.EXTRACTOR_NAME == "PyMuPDF"
        assert extractor.INPUT_MODE == "full_pdf"

    def test_is_api_based(self):
        """Check API-based extractor detection."""
        pymupdf = PyMuPDFExtractor()
        assert not pymupdf.is_api_based
        assert pymupdf.PROVIDER is None


class TestExtractorRegistry:
    """Tests for ExtractorRegistry."""

    def test_registry_has_all_extractors(self):
        """Registry should have all 9 extractors."""
        all_ids = ExtractorRegistry.list_all()
        expected = ["E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08", "E09"]
        for ext_id in expected:
            assert ext_id in all_ids, f"Missing extractor {ext_id}"

    def test_registry_get_extractor(self):
        """Can get extractor class by ID."""
        ext_class = ExtractorRegistry.get("E01")
        assert ext_class is not None
        assert ext_class.EXTRACTOR_ID == "E01"

    def test_registry_create_extractor(self):
        """Can create extractor instance."""
        extractor = ExtractorRegistry.create("E01")
        assert isinstance(extractor, PyMuPDFExtractor)

    def test_registry_unknown_extractor(self):
        """Creating unknown extractor raises ValueError."""
        with pytest.raises(ValueError, match="Unknown extractor"):
            ExtractorRegistry.create("E99")

    def test_registry_local_extractors(self):
        """Can get local (non-API) extractors."""
        local = ExtractorRegistry.get_local_extractors()
        local_ids = [e.EXTRACTOR_ID for e in local]
        assert "E01" in local_ids  # PyMuPDF
        assert "E02" in local_ids  # Tesseract

    def test_registry_api_extractors(self):
        """Can get API extractors."""
        api = ExtractorRegistry.get_api_extractors()
        api_ids = [e.EXTRACTOR_ID for e in api]
        assert "E07" in api_ids  # GPT-4o
        assert "E08" in api_ids  # Gemini Flash


class TestPyMuPDFExtractor:
    """Tests for PyMuPDF extractor."""

    @pytest.fixture
    def mock_pdf(self, tmp_path):
        """Create a mock PDF for testing."""
        # We can't easily create a real PDF, so we'll mock fitz
        return tmp_path / "test.pdf"

    def test_extractor_config(self):
        """Extractor accepts config."""
        extractor = PyMuPDFExtractor(config={"custom": "value"})
        assert extractor.config["custom"] == "value"

    @patch("src.extractors.pymupdf_extractor.fitz")
    def test_extract_creates_result(self, mock_fitz, mock_pdf):
        """Extract should return FullExtractionResult."""
        # Setup mock pages
        mock_page1 = MagicMock()
        mock_page1.get_text.return_value = "Page 1 text"
        mock_page1.find_tables.return_value = []

        mock_page2 = MagicMock()
        mock_page2.get_text.return_value = "Page 2 text"
        mock_page2.find_tables.return_value = []

        # Setup mock document
        mock_doc = MagicMock()
        mock_doc.__len__ = Mock(return_value=2)
        mock_doc.__getitem__ = Mock(side_effect=lambda i: [mock_page1, mock_page2][i])
        mock_doc.metadata = {"title": "Test", "author": ""}
        mock_fitz.open.return_value = mock_doc

        # Extract
        extractor = PyMuPDFExtractor()
        result = extractor.extract(mock_pdf, "test-run")

        # Verify
        assert isinstance(result, FullExtractionResult)
        assert result.extractor_id == "E01"
        assert result.run_id == "test-run"
        assert len(result.pages) == 2


class TestExtractionResult:
    """Tests for extraction result model."""

    def test_page_extraction_auto_counts(self):
        """PageExtraction calculates word/char counts."""
        page = PageExtraction(
            page_number=1,
            text="Hello world test",
        )
        assert page.word_count == 3
        assert page.char_count == 16

    def test_full_extraction_calculates_stats(self):
        """FullExtractionResult calculates statistics."""
        result = FullExtractionResult(
            run_id="test",
            extractor_id="E01",
            extractor_name="Test",
            document_name="test.pdf",
            document_path="/test.pdf",
            full_text="Hello world",
            pages=[
                PageExtraction(page_number=1, text="Hello"),
                PageExtraction(page_number=2, text="World"),
            ],
        )

        assert result.total_pages == 2
        assert result.successful_pages == 2
        assert result.success_rate == 1.0

    def test_extraction_to_dict_and_back(self):
        """Extraction can be serialized and deserialized."""
        original = FullExtractionResult(
            run_id="test",
            extractor_id="E01",
            extractor_name="Test",
            document_name="test.pdf",
            document_path="/test.pdf",
            full_text="Hello world",
            pages=[PageExtraction(page_number=1, text="Hello")],
        )

        data = original.to_dict()
        restored = FullExtractionResult.from_dict(data)

        assert restored.run_id == original.run_id
        assert restored.extractor_id == original.extractor_id
        assert len(restored.pages) == len(original.pages)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
