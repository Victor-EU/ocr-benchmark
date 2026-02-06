"""Base extractor abstract class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from ..models.extraction import FullExtractionResult, PageExtraction


class BaseExtractor(ABC):
    """Abstract base class for all extractors."""

    # Extractor metadata - override in subclasses
    EXTRACTOR_ID: str = "E00"
    EXTRACTOR_NAME: str = "Base Extractor"
    INPUT_MODE: str = "full_pdf"  # "full_pdf" | "page_images" | "batched_pages"
    PROVIDER: Optional[str] = None  # For rate limiting: "openai", "google", etc.

    def __init__(self, config: dict[str, Any] | None = None):
        """
        Initialize extractor.

        Args:
            config: Extractor-specific configuration
        """
        self.config = config or {}

    @abstractmethod
    def extract(self, pdf_path: Path, run_id: str) -> FullExtractionResult:
        """
        Extract text from a PDF document.

        Args:
            pdf_path: Path to the PDF file
            run_id: Unique run identifier

        Returns:
            FullExtractionResult with all extracted content
        """
        pass

    def extract_page(self, pdf_path: Path, page_number: int) -> PageExtraction:
        """
        Extract a single page. Override if extractor supports per-page extraction.

        Args:
            pdf_path: Path to the PDF file
            page_number: 1-indexed page number

        Returns:
            PageExtraction for the specified page
        """
        raise NotImplementedError(f"{self.EXTRACTOR_NAME} does not support per-page extraction")

    def _create_base_result(
        self,
        run_id: str,
        pdf_path: Path,
        started_at: datetime,
    ) -> FullExtractionResult:
        """Create a base result object with common fields populated."""
        return FullExtractionResult(
            run_id=run_id,
            extractor_id=self.EXTRACTOR_ID,
            extractor_name=self.EXTRACTOR_NAME,
            document_name=pdf_path.name,
            document_path=str(pdf_path),
            full_text="",
            input_mode=self.INPUT_MODE,
            started_at=started_at,
        )

    def _finalize_result(
        self,
        result: FullExtractionResult,
        completed_at: Optional[datetime] = None,
    ) -> FullExtractionResult:
        """Finalize result with timing and statistics."""
        result.completed_at = completed_at or datetime.now()

        if result.started_at:
            result.processing_time_ms = (
                result.completed_at - result.started_at
            ).total_seconds() * 1000

        if result.pages:
            result.total_pages = len(result.pages)
            result.successful_pages = sum(1 for p in result.pages if not p.error)
            result.failed_pages = [p.page_number for p in result.pages if p.error]

        if result.total_pages > 0:
            result.success_rate = result.successful_pages / result.total_pages
            if result.processing_time_ms > 0:
                result.time_per_page_ms = result.processing_time_ms / result.total_pages

        # Combine full text from pages if not already set
        if not result.full_text and result.pages:
            result.full_text = "\n\n".join(p.text for p in result.pages if p.text)

        # Combine full markdown from pages if available
        if not result.full_markdown and result.pages:
            md_pages = [p.markdown for p in result.pages if p.markdown]
            if md_pages:
                result.full_markdown = "\n\n---\n\n".join(md_pages)

        return result

    def validate_config(self) -> None:
        """Validate extractor configuration. Override to add custom validation."""
        pass

    @property
    def is_api_based(self) -> bool:
        """Check if this extractor uses an external API."""
        return self.PROVIDER is not None

    @property
    def requires_gpu(self) -> bool:
        """Check if this extractor requires GPU. Override if needed."""
        return False

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(id={self.EXTRACTOR_ID}, name={self.EXTRACTOR_NAME})"
