"""E02: Tesseract OCR extractor."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import structlog
from PIL import Image

from ..models.extraction import FullExtractionResult, PageExtraction
from ..utils.pdf_utils import pdf_to_images
from .base import BaseExtractor
from .registry import ExtractorRegistry

logger = structlog.get_logger()


@ExtractorRegistry.register
class TesseractExtractor(BaseExtractor):
    """Extract text using Tesseract OCR."""

    EXTRACTOR_ID = "E02"
    EXTRACTOR_NAME = "Tesseract"
    INPUT_MODE = "page_images"
    PROVIDER = None  # Local extractor

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)

        # Tesseract configuration
        self.lang = self.config.get("lang", "eng")
        self.oem = self.config.get("oem", 3)  # OCR Engine Mode
        self.psm = self.config.get("psm", 3)  # Page Segmentation Mode

        # Set tesseract path if provided
        tesseract_cmd = self.config.get("tesseract_cmd") or os.environ.get("TESSERACT_CMD")
        if tesseract_cmd:
            import pytesseract
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    def extract(self, pdf_path: Path, run_id: str) -> FullExtractionResult:
        """Extract text from all pages using Tesseract OCR."""
        import pytesseract

        started_at = datetime.now()
        result = self._create_base_result(run_id, pdf_path, started_at)
        result.raw_output_format = "text"
        result.page_alignment_method = "native"
        result.page_alignment_confidence = 1.0

        logger.info("Starting Tesseract extraction", pdf=pdf_path.name, lang=self.lang)

        try:
            # Convert PDF to images
            images = pdf_to_images(pdf_path, dpi=300)

            pages: list[PageExtraction] = []
            full_text_parts: list[str] = []

            # Build tesseract config string
            custom_config = f"--oem {self.oem} --psm {self.psm}"

            for page_num, img in enumerate(images, 1):
                page_start = datetime.now()

                try:
                    # Run OCR
                    text = pytesseract.image_to_string(
                        img,
                        lang=self.lang,
                        config=custom_config,
                    )

                    # Get confidence data
                    data = pytesseract.image_to_data(
                        img,
                        lang=self.lang,
                        config=custom_config,
                        output_type=pytesseract.Output.DICT,
                    )

                    # Calculate average confidence
                    confidences = [c for c in data["conf"] if c > 0]
                    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

                    full_text_parts.append(text)

                    page_extraction = PageExtraction(
                        page_number=page_num,
                        text=text,
                        confidence=avg_confidence / 100.0,  # Normalize to 0-1
                        extraction_time_ms=(datetime.now() - page_start).total_seconds() * 1000,
                    )
                    pages.append(page_extraction)

                except Exception as e:
                    logger.warning("Page extraction failed", page=page_num, error=str(e))
                    pages.append(PageExtraction(
                        page_number=page_num,
                        text="",
                        error=str(e),
                        extraction_time_ms=(datetime.now() - page_start).total_seconds() * 1000,
                    ))

            result.pages = pages
            result.full_text = "\n\n".join(full_text_parts)

        except Exception as e:
            logger.error("Tesseract extraction failed", error=str(e))
            from ..models.extraction import ExtractionErrorInfo
            result.errors.append(ExtractionErrorInfo(
                error_type="parse_error",
                error_message=str(e),
                timestamp=datetime.now(),
            ))

        return self._finalize_result(result)

    def extract_page(self, pdf_path: Path, page_number: int) -> PageExtraction:
        """Extract a single page."""
        import pytesseract

        # Convert single page to image
        images = pdf_to_images(pdf_path, dpi=300, page_range=(page_number, page_number))
        img = images[0]

        custom_config = f"--oem {self.oem} --psm {self.psm}"
        text = pytesseract.image_to_string(img, lang=self.lang, config=custom_config)

        return PageExtraction(
            page_number=page_number,
            text=text,
        )
