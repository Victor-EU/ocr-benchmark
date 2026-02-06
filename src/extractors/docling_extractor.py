"""E03: Docling document extractor with advanced OCR and table extraction."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import structlog

from ..models.extraction import (
    FullExtractionResult,
    PageExtraction,
    TableExtraction,
    SectionExtraction,
)
from .base import BaseExtractor
from .registry import ExtractorRegistry

logger = structlog.get_logger()


@ExtractorRegistry.register
class DoclingExtractor(BaseExtractor):
    """Extract text using IBM Docling with advanced OCR and table structure extraction."""

    EXTRACTOR_ID = "E03"
    EXTRACTOR_NAME = "Docling"
    INPUT_MODE = "full_pdf"
    PROVIDER = None  # Local extractor - no API cost

    # Supported OCR backends
    OCR_BACKENDS = ["easyocr", "tesseract", "tesseract_cli", "rapidocr", "ocrmac"]

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)

        # OCR configuration
        self.do_ocr = self.config.get("do_ocr", True)
        self.ocr_backend = self.config.get("ocr_backend", "easyocr")
        self.force_full_page_ocr = self.config.get("force_full_page_ocr", False)
        self.ocr_lang = self.config.get("ocr_lang", ["en"])

        # Table extraction configuration
        self.do_table_structure = self.config.get("do_table_structure", True)
        self.table_mode = self.config.get("table_mode", "accurate")  # "fast" or "accurate"
        self.do_cell_matching = self.config.get("do_cell_matching", True)

        # Accelerator configuration
        self.device = self.config.get("device", "auto")  # "auto", "cpu", "cuda", "mps"
        self.num_threads = self.config.get("num_threads", 4)

        # Validate OCR backend
        if self.ocr_backend not in self.OCR_BACKENDS:
            logger.warning(
                "Invalid OCR backend, using easyocr",
                provided=self.ocr_backend,
                valid=self.OCR_BACKENDS,
            )
            self.ocr_backend = "easyocr"

    def _create_pipeline_options(self):
        """Create PdfPipelineOptions with advanced configuration."""
        from docling.datamodel.pipeline_options import (
            PdfPipelineOptions,
            TableStructureOptions,
            AcceleratorOptions,
        )

        # Create accelerator options
        accelerator_options = AcceleratorOptions(
            num_threads=self.num_threads,
            device=self.device,
        )

        # Create table structure options
        table_options = TableStructureOptions(
            do_cell_matching=self.do_cell_matching,
        )

        # Set table mode (FAST or ACCURATE)
        try:
            from docling.datamodel.pipeline_options import TableFormerMode
            if self.table_mode.lower() == "accurate":
                table_options.mode = TableFormerMode.ACCURATE
            else:
                table_options.mode = TableFormerMode.FAST
        except ImportError:
            logger.debug("TableFormerMode not available, using default")

        # Create pipeline options
        pipeline_options = PdfPipelineOptions(
            do_ocr=self.do_ocr,
            do_table_structure=self.do_table_structure,
            table_structure_options=table_options,
            accelerator_options=accelerator_options,
        )

        # Configure OCR options based on backend
        if self.do_ocr:
            pipeline_options.ocr_options = self._create_ocr_options()

        return pipeline_options

    def _create_ocr_options(self):
        """Create OCR options based on configured backend."""
        try:
            if self.ocr_backend == "easyocr":
                from docling.datamodel.pipeline_options import EasyOcrOptions
                return EasyOcrOptions(
                    force_full_page_ocr=self.force_full_page_ocr,
                    lang=self.ocr_lang,
                )
            elif self.ocr_backend == "tesseract":
                from docling.datamodel.pipeline_options import TesseractOcrOptions
                return TesseractOcrOptions(
                    force_full_page_ocr=self.force_full_page_ocr,
                    lang=self.ocr_lang,
                )
            elif self.ocr_backend == "tesseract_cli":
                from docling.datamodel.pipeline_options import TesseractCliOcrOptions
                return TesseractCliOcrOptions(
                    force_full_page_ocr=self.force_full_page_ocr,
                    lang=self.ocr_lang,
                )
            elif self.ocr_backend == "rapidocr":
                from docling.datamodel.pipeline_options import RapidOcrOptions
                return RapidOcrOptions(
                    force_full_page_ocr=self.force_full_page_ocr,
                )
            elif self.ocr_backend == "ocrmac":
                from docling.datamodel.pipeline_options import OcrMacOptions
                return OcrMacOptions(
                    force_full_page_ocr=self.force_full_page_ocr,
                    lang=self.ocr_lang,
                )
        except ImportError as e:
            logger.warning(f"OCR backend {self.ocr_backend} not available: {e}")

        # Fallback to EasyOCR
        try:
            from docling.datamodel.pipeline_options import EasyOcrOptions
            return EasyOcrOptions(force_full_page_ocr=self.force_full_page_ocr)
        except ImportError:
            return None

    def extract(self, pdf_path: Path, run_id: str) -> FullExtractionResult:
        """Extract text from PDF using Docling with advanced configuration."""
        from docling.document_converter import DocumentConverter
        from docling.datamodel.base_models import InputFormat
        from docling.document_converter import PdfFormatOption

        started_at = datetime.now()
        result = self._create_base_result(run_id, pdf_path, started_at)
        result.raw_output_format = "markdown"
        result.page_alignment_method = "native"
        result.page_alignment_confidence = 0.92  # Docling with OCR has good page boundaries

        logger.info(
            "Starting Docling extraction",
            pdf=pdf_path.name,
            ocr_enabled=self.do_ocr,
            ocr_backend=self.ocr_backend,
            table_mode=self.table_mode,
            device=self.device,
        )

        try:
            # Create pipeline options with advanced configuration
            pipeline_options = self._create_pipeline_options()

            # Initialize converter with options
            converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
                }
            )

            # Convert document and track timing
            conversion_start = datetime.now()
            doc_result = converter.convert(str(pdf_path))
            conversion_elapsed_ms = (datetime.now() - conversion_start).total_seconds() * 1000

            # Get markdown output
            markdown_text = doc_result.document.export_to_markdown()
            result.full_markdown = markdown_text
            result.full_text = self._markdown_to_plain(markdown_text)

            # Extract structured content
            pages: list[PageExtraction] = []
            all_tables: list[TableExtraction] = []
            all_sections: list[SectionExtraction] = []

            # Process document structure
            doc = doc_result.document

            # Get tables
            table_idx = 0
            for item in doc.tables:
                table_idx += 1
                page_num = getattr(item, "page_no", 1) or 1

                # Export table to markdown
                table_md = item.export_to_markdown() if hasattr(item, "export_to_markdown") else ""

                # Try to get table data
                headers = []
                rows = []
                if hasattr(item, "data") and item.data:
                    if len(item.data) > 0:
                        headers = [str(cell) for cell in item.data[0]] if item.data[0] else []
                        rows = [[str(cell) for cell in row] for row in item.data[1:]]

                all_tables.append(TableExtraction(
                    table_id=f"t{page_num}_{table_idx}",
                    page_number=page_num,
                    markdown=table_md,
                    headers=headers,
                    rows=rows,
                    num_rows=len(rows),
                    num_cols=len(headers) if headers else (len(rows[0]) if rows else 0),
                ))

            # Get sections/headings
            section_idx = 0
            for item in doc.texts:
                if hasattr(item, "label") and "heading" in str(item.label).lower():
                    section_idx += 1
                    page_num = getattr(item, "page_no", 1) or 1

                    # Try to determine heading level
                    level = 1
                    label_str = str(item.label).lower()
                    if "h1" in label_str or "title" in label_str:
                        level = 1
                    elif "h2" in label_str:
                        level = 2
                    elif "h3" in label_str:
                        level = 3

                    all_sections.append(SectionExtraction(
                        section_id=f"s{section_idx}",
                        title=item.text if hasattr(item, "text") else "",
                        level=level,
                        page_number=page_num,
                    ))

            # Split markdown into pages and track per-page timing
            page_texts = self._split_into_pages(markdown_text, doc)
            num_pages = len(page_texts)

            # Calculate per-page timing (distribute evenly - local extractor, $0 cost)
            per_page_time_ms = conversion_elapsed_ms / num_pages if num_pages > 0 else 0

            for page_num, (text, md) in enumerate(page_texts, 1):
                page_tables = [t for t in all_tables if t.page_number == page_num]
                pages.append(PageExtraction(
                    page_number=page_num,
                    text=text,
                    markdown=md,
                    tables=page_tables,
                    extraction_time_ms=per_page_time_ms,
                    estimated_cost_usd=0.0,  # Local extractor - no API cost
                ))

            result.pages = pages
            result.tables = all_tables
            result.sections = all_sections
            result.estimated_cost_usd = 0.0  # Local extractor - no API cost

            # Store raw response for debugging
            result.raw_api_response = {
                "format": "docling",
                "num_pages": len(pages),
                "num_tables": len(all_tables),
                "num_sections": len(all_sections),
                "ocr_enabled": self.do_ocr,
                "ocr_backend": self.ocr_backend,
                "table_mode": self.table_mode,
                "force_full_page_ocr": self.force_full_page_ocr,
                "device": self.device,
            }

        except ImportError as e:
            logger.error("Docling import failed - ensure docling is installed", error=str(e))
            from ..models.extraction import ExtractionErrorInfo
            result.errors.append(ExtractionErrorInfo(
                error_type="parse_error",
                error_message=f"Docling import failed: {e}. Install with: pip install docling[easyocr]",
                timestamp=datetime.now(),
            ))
        except Exception as e:
            logger.error("Docling extraction failed", error=str(e))
            from ..models.extraction import ExtractionErrorInfo
            result.errors.append(ExtractionErrorInfo(
                error_type="parse_error",
                error_message=str(e),
                timestamp=datetime.now(),
            ))

        return self._finalize_result(result)

    def _markdown_to_plain(self, markdown: str) -> str:
        """Convert markdown to plain text."""
        import re

        # Remove headers
        text = re.sub(r"^#+\s+", "", markdown, flags=re.MULTILINE)
        # Remove bold/italic
        text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
        text = re.sub(r"\*([^*]+)\*", r"\1", text)
        # Remove links
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
        # Remove images
        text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)

        return text

    def _split_into_pages(self, markdown: str, doc: Any) -> list[tuple[str, str]]:
        """Split markdown into per-page content."""
        # Try to use document page information
        try:
            # If we can get page boundaries from doc, use them
            if hasattr(doc, "pages") and doc.pages:
                pages = []
                for page in doc.pages:
                    page_md = page.export_to_markdown() if hasattr(page, "export_to_markdown") else ""
                    page_text = self._markdown_to_plain(page_md)
                    pages.append((page_text, page_md))
                if pages:
                    return pages

            # Try getting page count and splitting evenly
            num_pages = getattr(doc, "num_pages", None)
            if num_pages and num_pages > 1:
                # Look for page break patterns
                if "\n---\n" in markdown:
                    parts = markdown.split("\n---\n")
                    if len(parts) >= num_pages:
                        return [(self._markdown_to_plain(p), p) for p in parts[:num_pages]]

                # Try splitting by form feed or page markers
                import re
                page_pattern = r"(?:\f|<!-- ?page ?\d+ ?-->|\n-{3,}\n)"
                parts = re.split(page_pattern, markdown)
                if len(parts) >= num_pages:
                    return [(self._markdown_to_plain(p.strip()), p.strip()) for p in parts[:num_pages] if p.strip()]

            # Fallback: return as single page
            return [(self._markdown_to_plain(markdown), markdown)]

        except Exception as e:
            logger.debug(f"Error splitting pages: {e}")
            return [(self._markdown_to_plain(markdown), markdown)]
