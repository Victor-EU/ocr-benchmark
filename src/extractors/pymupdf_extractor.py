"""E01: PyMuPDF text extractor."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import structlog

from ..models.extraction import (
    FullExtractionResult,
    PageExtraction,
    TableExtraction,
    BoundingBox,
)
from .base import BaseExtractor
from .registry import ExtractorRegistry

logger = structlog.get_logger()


@ExtractorRegistry.register
class PyMuPDFExtractor(BaseExtractor):
    """Extract text using PyMuPDF (fitz)."""

    EXTRACTOR_ID = "E01"
    EXTRACTOR_NAME = "PyMuPDF"
    INPUT_MODE = "full_pdf"
    PROVIDER = None  # Local extractor

    def extract(self, pdf_path: Path, run_id: str) -> FullExtractionResult:
        """Extract text from all pages using PyMuPDF."""
        started_at = datetime.now()
        result = self._create_base_result(run_id, pdf_path, started_at)
        result.raw_output_format = "text"
        result.page_alignment_method = "native"
        result.page_alignment_confidence = 1.0

        logger.info("Starting PyMuPDF extraction", pdf=pdf_path.name)

        try:
            doc = fitz.open(str(pdf_path))
            pages: list[PageExtraction] = []
            all_tables: list[TableExtraction] = []
            full_text_parts: list[str] = []

            for page_num in range(len(doc)):
                page_start = datetime.now()
                page = doc[page_num]

                # Extract text
                text = page.get_text("text")
                full_text_parts.append(text)

                # Extract tables (basic detection)
                tables = self._extract_tables(page, page_num + 1)
                all_tables.extend(tables)

                # Create page extraction
                page_extraction = PageExtraction(
                    page_number=page_num + 1,
                    text=text,
                    tables=tables,
                    extraction_time_ms=(datetime.now() - page_start).total_seconds() * 1000,
                )
                pages.append(page_extraction)

            doc.close()

            result.pages = pages
            result.tables = all_tables
            result.full_text = "\n\n".join(full_text_parts)

            # Extract document metadata
            doc = fitz.open(str(pdf_path))
            result.metadata_extracted = {
                "title": doc.metadata.get("title", ""),
                "author": doc.metadata.get("author", ""),
                "subject": doc.metadata.get("subject", ""),
                "creator": doc.metadata.get("creator", ""),
            }
            doc.close()

        except Exception as e:
            logger.error("PyMuPDF extraction failed", error=str(e))
            result.errors.append(
                self._create_error("parse_error", str(e))
            )

        return self._finalize_result(result)

    def _extract_tables(self, page: fitz.Page, page_number: int) -> list[TableExtraction]:
        """Extract tables from a page using PyMuPDF's table detection."""
        tables: list[TableExtraction] = []

        try:
            # PyMuPDF 1.23+ has find_tables()
            if hasattr(page, "find_tables"):
                found_tables = page.find_tables()
                for i, table in enumerate(found_tables):
                    # Extract table data
                    data = table.extract()
                    if not data:
                        continue

                    headers = data[0] if data else []
                    rows = data[1:] if len(data) > 1 else []

                    # Convert to markdown
                    markdown = self._table_to_markdown(headers, rows)

                    tables.append(TableExtraction(
                        table_id=f"t{page_number}_{i+1}",
                        page_number=page_number,
                        headers=headers,
                        rows=rows,
                        num_rows=len(rows),
                        num_cols=len(headers) if headers else (len(rows[0]) if rows else 0),
                        markdown=markdown,
                    ))
        except Exception as e:
            logger.debug("Table extraction failed", page=page_number, error=str(e))

        return tables

    def _table_to_markdown(self, headers: list[str], rows: list[list[str]]) -> str:
        """Convert table to markdown format."""
        if not headers and not rows:
            return ""

        lines = []

        # Header row
        if headers:
            lines.append("| " + " | ".join(str(h) for h in headers) + " |")
            lines.append("| " + " | ".join("---" for _ in headers) + " |")

        # Data rows
        for row in rows:
            lines.append("| " + " | ".join(str(cell) for cell in row) + " |")

        return "\n".join(lines)

    def _create_error(self, error_type: str, message: str):
        """Create an error info object."""
        from ..models.extraction import ExtractionErrorInfo
        return ExtractionErrorInfo(
            error_type=error_type,
            error_message=message,
            timestamp=datetime.now(),
        )

    def extract_page(self, pdf_path: Path, page_number: int) -> PageExtraction:
        """Extract a single page."""
        doc = fitz.open(str(pdf_path))
        page = doc[page_number - 1]

        text = page.get_text("text")
        tables = self._extract_tables(page, page_number)

        doc.close()

        return PageExtraction(
            page_number=page_number,
            text=text,
            tables=tables,
        )
