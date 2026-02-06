"""E05: LlamaParse extractor."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

import structlog

from ..models.extraction import (
    FullExtractionResult,
    PageExtraction,
    TableExtraction,
)
from .base import BaseExtractor
from .registry import ExtractorRegistry

logger = structlog.get_logger()


@ExtractorRegistry.register
class LlamaParseExtractor(BaseExtractor):
    """Extract text using LlamaParse API."""

    EXTRACTOR_ID = "E05"
    EXTRACTOR_NAME = "LlamaParse"
    INPUT_MODE = "full_pdf"
    PROVIDER = "llama_cloud"

    # Pricing (as of 2024)
    COST_PER_PAGE = 0.003  # $0.003 per page

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)

        self.api_key = self.config.get("api_key") or os.environ.get("LLAMA_CLOUD_API_KEY")
        self.result_type = self.config.get("result_type", "markdown")

        if not self.api_key:
            logger.warning("LLAMA_CLOUD_API_KEY not set")

    def extract(self, pdf_path: Path, run_id: str) -> FullExtractionResult:
        """Extract text from PDF using LlamaParse."""
        from llama_parse import LlamaParse
        import nest_asyncio

        # Allow nested async for Jupyter compatibility
        nest_asyncio.apply()

        started_at = datetime.now()
        result = self._create_base_result(run_id, pdf_path, started_at)
        result.raw_output_format = self.result_type
        result.page_alignment_method = "markers"
        result.page_alignment_confidence = 0.85

        logger.info("Starting LlamaParse extraction", pdf=pdf_path.name)

        try:
            # Initialize parser
            parser = LlamaParse(
                api_key=self.api_key,
                result_type=self.result_type,
                verbose=False,
            )

            # Parse document and track timing
            api_start_time = datetime.now()
            documents = parser.load_data(str(pdf_path))
            api_elapsed_ms = (datetime.now() - api_start_time).total_seconds() * 1000
            result.api_calls = 1

            # Process results
            if documents:
                # LlamaParse returns one document per file
                doc = documents[0]
                full_text = doc.text

                if self.result_type == "markdown":
                    result.full_markdown = full_text
                    result.full_text = self._markdown_to_plain(full_text)
                else:
                    result.full_text = full_text

                # Split into pages with per-page metrics
                pages = self._split_into_pages(full_text)

                # Calculate per-page timing and set cost
                num_pages = len(pages)
                per_page_time_ms = api_elapsed_ms / num_pages if num_pages > 0 else 0

                # Apply per-page metrics to each page
                for page in pages:
                    page.extraction_time_ms = per_page_time_ms
                    page.estimated_cost_usd = self.COST_PER_PAGE

                result.pages = pages

                # Extract tables from markdown
                if self.result_type == "markdown":
                    result.tables = self._extract_tables_from_markdown(full_text)

                # Estimate total cost
                result.estimated_cost_usd = num_pages * self.COST_PER_PAGE

            result.raw_api_response = {
                "num_documents": len(documents),
                "result_type": self.result_type,
            }

        except Exception as e:
            logger.error("LlamaParse extraction failed", error=str(e))
            from ..models.extraction import ExtractionErrorInfo
            result.errors.append(ExtractionErrorInfo(
                error_type="api_error",
                error_message=str(e),
                timestamp=datetime.now(),
            ))

        return self._finalize_result(result)

    def _markdown_to_plain(self, markdown: str) -> str:
        """Convert markdown to plain text."""
        import re

        text = re.sub(r"^#+\s+", "", markdown, flags=re.MULTILINE)
        text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
        text = re.sub(r"\*([^*]+)\*", r"\1", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
        text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)

        return text

    def _split_into_pages(self, text: str) -> list[PageExtraction]:
        """Split text into pages based on markers."""
        import re

        pages: list[PageExtraction] = []

        # LlamaParse often includes page markers like "---" or "Page X"
        # Try different splitting strategies

        # Strategy 1: Look for page markers
        page_pattern = r"(?:^|\n)(?:---+|Page\s+\d+|\\pagebreak)(?:\n|$)"
        parts = re.split(page_pattern, text, flags=re.IGNORECASE)

        if len(parts) > 1:
            for i, part in enumerate(parts, 1):
                part = part.strip()
                if part:
                    pages.append(PageExtraction(
                        page_number=i,
                        text=self._markdown_to_plain(part) if self.result_type == "markdown" else part,
                        markdown=part if self.result_type == "markdown" else None,
                    ))
        else:
            # Fallback: treat as single page
            pages.append(PageExtraction(
                page_number=1,
                text=self._markdown_to_plain(text) if self.result_type == "markdown" else text,
                markdown=text if self.result_type == "markdown" else None,
            ))

        return pages

    def _extract_tables_from_markdown(self, markdown: str) -> list[TableExtraction]:
        """Extract tables from markdown text."""
        import re

        tables: list[TableExtraction] = []

        # Find markdown tables
        table_pattern = r"(\|[^\n]+\|\n(?:\|[-:| ]+\|\n)?(?:\|[^\n]+\|\n)+)"
        matches = re.finditer(table_pattern, markdown)

        for i, match in enumerate(matches, 1):
            table_md = match.group(1)
            lines = table_md.strip().split("\n")

            # Parse header
            header_line = lines[0] if lines else ""
            headers = [cell.strip() for cell in header_line.split("|") if cell.strip()]

            # Parse rows (skip separator line if present)
            rows = []
            for line in lines[1:]:
                if re.match(r"^\|[-:| ]+\|$", line):
                    continue
                cells = [cell.strip() for cell in line.split("|") if cell.strip()]
                if cells:
                    rows.append(cells)

            tables.append(TableExtraction(
                table_id=f"t{i}",
                page_number=1,  # Can't determine page without more context
                headers=headers,
                rows=rows,
                num_rows=len(rows),
                num_cols=len(headers),
                markdown=table_md,
            ))

        return tables
