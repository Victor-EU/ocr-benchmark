"""E06: Landing AI ADE extractor."""

from __future__ import annotations

import os
import time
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
class LandingAIExtractor(BaseExtractor):
    """Extract text using Landing AI ADE API."""

    EXTRACTOR_ID = "E06"
    EXTRACTOR_NAME = "Landing AI"
    INPUT_MODE = "full_pdf"
    PROVIDER = "landing_ai"

    # Pricing (as of 2025) - $0.01 per page
    COST_PER_PAGE = 0.01

    # Landing AI has a 100-page limit per request
    MAX_PAGES_PER_REQUEST = 100

    # Rate limiting - delay between chunks to avoid 429 errors
    DELAY_BETWEEN_CHUNKS_SECONDS = 65  # ~1 request per minute

    # Retry configuration
    MAX_RETRIES = 3
    RETRY_BASE_DELAY_SECONDS = 120  # Start with 2 minutes on rate limit

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)

        # Landing AI ADE uses VISION_AGENT_API_KEY
        self.api_key = (
            self.config.get("api_key") or
            os.environ.get("VISION_AGENT_API_KEY") or
            os.environ.get("LANDINGAI_API_KEY")
        )

        if not self.api_key:
            logger.warning("VISION_AGENT_API_KEY not set for Landing AI")

    def extract(self, pdf_path: Path, run_id: str) -> FullExtractionResult:
        """Extract text from PDF using Landing AI ADE."""
        started_at = datetime.now()
        result = self._create_base_result(run_id, pdf_path, started_at)
        result.raw_output_format = "markdown"
        result.page_alignment_method = "native"
        result.page_alignment_confidence = 0.95

        logger.info("Starting Landing AI ADE extraction", pdf=pdf_path.name)

        try:
            # Import required libraries
            from landingai_ade import LandingAIADE
            import fitz  # PyMuPDF for PDF splitting

            # Get total page count
            pdf_doc = fitz.open(pdf_path)
            total_pages = pdf_doc.page_count
            pdf_doc.close()

            logger.info("PDF has pages", total_pages=total_pages)

            # Initialize client
            client = LandingAIADE(apikey=self.api_key)

            # Process in chunks if needed
            all_pages: list[PageExtraction] = []
            all_tables: list[TableExtraction] = []
            all_markdown_parts: list[str] = []
            total_api_time_ms = 0
            api_calls = 0
            table_count = 0

            # Calculate chunks
            num_chunks = (total_pages + self.MAX_PAGES_PER_REQUEST - 1) // self.MAX_PAGES_PER_REQUEST

            logger.info(
                "Processing PDF in chunks",
                total_pages=total_pages,
                num_chunks=num_chunks,
                pages_per_chunk=self.MAX_PAGES_PER_REQUEST,
            )

            for chunk_idx in range(num_chunks):
                start_page = chunk_idx * self.MAX_PAGES_PER_REQUEST
                end_page = min((chunk_idx + 1) * self.MAX_PAGES_PER_REQUEST, total_pages)

                logger.info(
                    "Processing chunk",
                    chunk=chunk_idx + 1,
                    total_chunks=num_chunks,
                    pages=f"{start_page + 1}-{end_page}",
                )

                # Extract chunk of PDF
                chunk_pdf_bytes = self._extract_pdf_pages(pdf_path, start_page, end_page)

                # Send to Landing AI with retry logic for rate limits
                parse_response = None
                chunk_api_time_ms = 0

                for retry in range(self.MAX_RETRIES):
                    try:
                        api_start_time = datetime.now()

                        parse_response = client.parse(
                            document=chunk_pdf_bytes,
                            split="page",
                            timeout=300.0,  # 5 minute timeout per chunk
                        )

                        chunk_api_time_ms = (datetime.now() - api_start_time).total_seconds() * 1000
                        api_calls += 1
                        break  # Success, exit retry loop

                    except Exception as e:
                        error_str = str(e)
                        if "429" in error_str or "Rate limit" in error_str.lower():
                            retry_delay = self.RETRY_BASE_DELAY_SECONDS * (2 ** retry)
                            logger.warning(
                                "Rate limit hit, retrying",
                                chunk=chunk_idx + 1,
                                retry=retry + 1,
                                max_retries=self.MAX_RETRIES,
                                delay_seconds=retry_delay,
                            )
                            if retry < self.MAX_RETRIES - 1:
                                time.sleep(retry_delay)
                            else:
                                raise  # Re-raise on final retry
                        else:
                            raise  # Re-raise non-rate-limit errors

                total_api_time_ms += chunk_api_time_ms

                # Process chunk results
                if parse_response:
                    chunk_markdown = parse_response.markdown if hasattr(parse_response, "markdown") else ""
                    all_markdown_parts.append(chunk_markdown)

                    # Get pages from splits
                    if hasattr(parse_response, "splits") and parse_response.splits:
                        for i, split in enumerate(parse_response.splits):
                            page_num = start_page + i + 1  # Actual page number
                            page_md = split.markdown if hasattr(split, "markdown") else ""
                            page_text = self._markdown_to_plain(page_md)

                            all_pages.append(PageExtraction(
                                page_number=page_num,
                                text=page_text,
                                markdown=page_md,
                                extraction_time_ms=chunk_api_time_ms / len(parse_response.splits),
                                estimated_cost_usd=self.COST_PER_PAGE,
                            ))

                    # Extract tables from chunks
                    if hasattr(parse_response, "chunks") and parse_response.chunks:
                        for chunk in parse_response.chunks:
                            chunk_type = getattr(chunk, "chunk_type", "")
                            if chunk_type == "table":
                                table_count += 1
                                # Adjust page number for chunk offset
                                page_num = start_page + getattr(chunk, "page", 1)
                                table_md = getattr(chunk, "markdown", "")

                                all_tables.append(TableExtraction(
                                    table_id=f"t{table_count}",
                                    page_number=page_num,
                                    markdown=table_md,
                                ))

                logger.info(
                    "Chunk complete",
                    chunk=chunk_idx + 1,
                    pages_extracted=len(all_pages),
                    time_ms=chunk_api_time_ms,
                )

                # Rate limiting delay between chunks (except for last chunk)
                if chunk_idx < num_chunks - 1:
                    logger.info(
                        "Rate limit delay before next chunk",
                        delay_seconds=self.DELAY_BETWEEN_CHUNKS_SECONDS,
                    )
                    time.sleep(self.DELAY_BETWEEN_CHUNKS_SECONDS)

            # Combine results
            result.full_markdown = "\n\n---\n\n".join(all_markdown_parts)
            result.full_text = self._markdown_to_plain(result.full_markdown)
            result.pages = all_pages
            result.tables = all_tables
            result.api_calls = api_calls
            result.estimated_cost_usd = len(all_pages) * self.COST_PER_PAGE

            result.raw_api_response = {
                "has_markdown": bool(result.full_markdown),
                "num_pages": len(all_pages),
                "num_chunks_processed": num_chunks,
                "num_tables": len(all_tables),
                "total_api_time_ms": total_api_time_ms,
            }

            logger.info(
                "Landing AI extraction complete",
                pages=len(all_pages),
                tables=len(all_tables),
                time_ms=total_api_time_ms,
                api_calls=api_calls,
            )

        except ImportError as e:
            logger.error("Required library not installed", error=str(e))
            from ..models.extraction import ExtractionErrorInfo
            result.errors.append(ExtractionErrorInfo(
                error_type="parse_error",
                error_message=f"Required library not installed. Install with: pip install landingai-ade PyMuPDF. Error: {e}",
                timestamp=datetime.now(),
            ))
        except Exception as e:
            logger.error("Landing AI extraction failed", error=str(e))
            from ..models.extraction import ExtractionErrorInfo
            result.errors.append(ExtractionErrorInfo(
                error_type="api_error",
                error_message=str(e),
                timestamp=datetime.now(),
            ))

        return self._finalize_result(result)

    def _extract_pdf_pages(self, pdf_path: Path, start_page: int, end_page: int) -> bytes:
        """Extract a range of pages from PDF as bytes."""
        import fitz  # PyMuPDF
        import io

        src_doc = fitz.open(pdf_path)
        new_doc = fitz.open()

        # Copy pages (0-indexed)
        for page_num in range(start_page, end_page):
            new_doc.insert_pdf(src_doc, from_page=page_num, to_page=page_num)

        # Get bytes
        pdf_bytes = new_doc.tobytes()

        new_doc.close()
        src_doc.close()

        return pdf_bytes

    def _markdown_to_plain(self, markdown: str) -> str:
        """Convert markdown to plain text."""
        import re

        text = re.sub(r"^#+\s+", "", markdown, flags=re.MULTILINE)
        text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
        text = re.sub(r"\*([^*]+)\*", r"\1", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

        return text

    def _split_into_pages(self, text: str) -> list[PageExtraction]:
        """Split text into pages."""
        import re

        pages: list[PageExtraction] = []

        # Try splitting by page markers
        parts = re.split(r"\n---+\n", text)

        for i, part in enumerate(parts, 1):
            part = part.strip()
            if part:
                pages.append(PageExtraction(
                    page_number=i,
                    text=self._markdown_to_plain(part),
                    markdown=part,
                ))

        if not pages:
            pages.append(PageExtraction(
                page_number=1,
                text=self._markdown_to_plain(text),
                markdown=text,
            ))

        return pages
