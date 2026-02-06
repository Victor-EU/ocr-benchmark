"""E09: Gemini 1.5 Pro extractor with page images."""

from __future__ import annotations

import base64
import os
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, List

import structlog
from PIL import Image

from ..models.extraction import FullExtractionResult, PageExtraction, TableExtraction
from ..utils.pdf_utils import pdf_to_images, estimate_image_tokens, create_table_extractions
from .base import BaseExtractor
from .registry import ExtractorRegistry

logger = structlog.get_logger()


EXTRACTION_PROMPT = """You are an expert document OCR system. Extract ALL text from the provided document page(s) exactly as it appears.

Instructions:
1. Extract ALL text content, including headers, body text, footnotes, captions, and any text in figures/charts
2. Preserve the reading order and document structure
3. For tables, convert them to markdown table format
4. Mark each page clearly with "--- Page X ---" at the start
5. Do NOT summarize or skip any content
6. Include numbers, dates, and special characters exactly as shown
7. If text is unclear, make your best attempt and note with [unclear]

Output the complete extracted text for each page."""


@ExtractorRegistry.register
class GeminiProExtractor(BaseExtractor):
    """Extract text using Gemini 1.5 Pro with page images."""

    EXTRACTOR_ID = "E09"
    EXTRACTOR_NAME = "Gemini Pro"
    INPUT_MODE = "batched_pages"  # Changed from full_pdf to batched_pages
    PROVIDER = "google"

    # Gemini Pro limits
    MAX_IMAGES_PER_REQUEST = 50  # Gemini can handle many images
    MAX_TOKENS_PER_REQUEST = 2000000  # 2M context window for Pro
    TARGET_OUTPUT_TOKENS = 65536

    # Pricing (Gemini 1.5 Pro)
    INPUT_COST_PER_1K = 0.00125   # $1.25 per 1M input tokens
    OUTPUT_COST_PER_1K = 0.005    # $5 per 1M output tokens

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)

        self.api_key = self.config.get("api_key") or os.environ.get("GOOGLE_API_KEY")
        self.model = self.config.get("model", "gemini-1.5-pro")
        self.batch_size = self.config.get("batch_size", 25)  # Pages per batch (Pro has larger context)
        self.image_dpi = self.config.get("dpi", 150)  # DPI for images

        if not self.api_key:
            logger.warning("GOOGLE_API_KEY not set")

        self._client = None

    def _get_client(self):
        """Get or create Gemini client."""
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def extract(self, pdf_path: Path, run_id: str) -> FullExtractionResult:
        """Extract text from all pages using Gemini Pro with page images."""
        started_at = datetime.now()
        result = self._create_base_result(run_id, pdf_path, started_at)
        result.raw_output_format = "markdown"
        result.page_alignment_method = "markers"
        result.page_alignment_confidence = 0.95

        logger.info(
            "Starting Gemini Pro extraction with page images",
            pdf=pdf_path.name,
            model=self.model,
        )

        try:
            # Convert PDF to images
            images = pdf_to_images(pdf_path, dpi=self.image_dpi)
            logger.info("Converted PDF to images", num_pages=len(images), dpi=self.image_dpi)

            # Estimate tokens per image
            if images:
                sample_img = images[0]
                tokens_per_image = estimate_image_tokens(
                    sample_img.width,
                    sample_img.height,
                    "high",
                )
            else:
                tokens_per_image = 1000

            # Calculate optimal batch size
            available_tokens = self.MAX_TOKENS_PER_REQUEST - self.TARGET_OUTPUT_TOKENS - 1000
            token_based_batch = available_tokens // tokens_per_image
            batch_size = min(
                self.MAX_IMAGES_PER_REQUEST,
                token_based_batch,
                self.batch_size,
            )
            batch_size = max(1, batch_size)

            logger.info(
                "Batch size calculated",
                batch_size=batch_size,
                tokens_per_image=tokens_per_image,
                total_pages=len(images),
            )

            # Process in batches
            all_pages: List[PageExtraction] = []
            total_input_tokens = 0
            total_output_tokens = 0
            api_calls = 0

            for batch_start in range(0, len(images), batch_size):
                batch_end = min(batch_start + batch_size, len(images))
                batch_images = images[batch_start:batch_end]

                batch_pages, input_tokens, output_tokens = self._process_batch(
                    batch_images,
                    batch_start,
                )

                all_pages.extend(batch_pages)
                total_input_tokens += input_tokens
                total_output_tokens += output_tokens
                api_calls += 1

                logger.debug(
                    "Batch completed",
                    batch_start=batch_start + 1,
                    batch_end=batch_end,
                    pages_extracted=len(batch_pages),
                )

            result.pages = all_pages
            result.input_tokens = total_input_tokens
            result.output_tokens = total_output_tokens
            result.api_calls = api_calls

            # Combine full text
            result.full_text = "\n\n".join(p.text for p in all_pages if p.text)
            result.full_markdown = "\n\n---\n\n".join(
                p.markdown for p in all_pages if p.markdown
            )

            # Calculate cost
            result.estimated_cost_usd = (
                (total_input_tokens / 1000 * self.INPUT_COST_PER_1K) +
                (total_output_tokens / 1000 * self.OUTPUT_COST_PER_1K)
            )

        except Exception as e:
            logger.error("Gemini Pro extraction failed", error=str(e))
            from ..models.extraction import ExtractionErrorInfo
            result.errors.append(ExtractionErrorInfo(
                error_type="api_error",
                error_message=str(e),
                timestamp=datetime.now(),
            ))

        return self._finalize_result(result)

    def _calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost in USD for given token counts."""
        return (
            (input_tokens / 1000 * self.INPUT_COST_PER_1K) +
            (output_tokens / 1000 * self.OUTPUT_COST_PER_1K)
        )

    def _process_batch(
        self,
        images: List[Image.Image],
        start_page: int,
    ) -> tuple[List[PageExtraction], int, int]:
        """Process a batch of page images in a single API call."""
        client = self._get_client()
        from google.genai import types
        batch_start_time = datetime.now()

        # Build content parts
        parts = [types.Part.from_text(EXTRACTION_PROMPT)]

        for i, img in enumerate(images):
            page_num = start_page + i + 1

            # Convert image to bytes
            buffer = BytesIO()
            img.save(buffer, format="PNG")
            image_bytes = buffer.getvalue()

            # Add image part
            parts.append(types.Part.from_bytes(
                data=image_bytes,
                mime_type="image/png",
            ))
            parts.append(types.Part.from_text(f"[This is Page {page_num}]"))

        # Make API call
        response = client.models.generate_content(
            model=self.model,
            contents=[types.Content(parts=parts)],
            config=types.GenerateContentConfig(
                temperature=0,
                max_output_tokens=self.TARGET_OUTPUT_TOKENS,
            ),
        )

        # Calculate batch timing
        batch_elapsed_ms = (datetime.now() - batch_start_time).total_seconds() * 1000

        # Parse response
        response_text = response.text or ""
        input_tokens = 0
        output_tokens = 0

        if hasattr(response, "usage_metadata") and response.usage_metadata:
            input_tokens = response.usage_metadata.prompt_token_count or 0
            output_tokens = response.usage_metadata.candidates_token_count or 0

        # Calculate per-page metrics (distribute evenly across batch)
        num_pages = len(images)
        per_page_time_ms = batch_elapsed_ms / num_pages
        per_page_input_tokens = input_tokens // num_pages
        per_page_output_tokens = output_tokens // num_pages
        per_page_cost = self._calculate_cost(per_page_input_tokens, per_page_output_tokens)

        # Split by page markers and apply per-page metrics
        pages = self._parse_batch_response(
            response_text, start_page, num_pages,
            per_page_time_ms, per_page_input_tokens, per_page_output_tokens, per_page_cost
        )

        return pages, input_tokens, output_tokens

    def _parse_batch_response(
        self,
        response_text: str,
        start_page: int,
        num_pages: int,
        per_page_time_ms: float = 0.0,
        per_page_input_tokens: int = 0,
        per_page_output_tokens: int = 0,
        per_page_cost: float = 0.0,
    ) -> List[PageExtraction]:
        """Parse batch response and split by page markers."""
        import re

        pages: List[PageExtraction] = []

        # Try to split by page markers
        page_pattern = r"(?:^|\n)(?:---\s*Page\s*(\d+)\s*---|##\s*Page\s*(\d+)|\[Page\s*(\d+)\])"
        parts = re.split(page_pattern, response_text, flags=re.IGNORECASE)

        if len(parts) > 1:
            current_page = start_page
            for i, part in enumerate(parts):
                if part is None:
                    continue

                if part.isdigit():
                    current_page = int(part)
                    continue

                part = part.strip()
                if part:
                    page_num = current_page if current_page <= start_page + num_pages else start_page + len(pages) + 1

                    # Parse tables from markdown
                    page_tables = create_table_extractions(part, page_num)

                    pages.append(PageExtraction(
                        page_number=page_num,
                        text=self._markdown_to_plain(part),
                        markdown=part,
                        tables=page_tables,
                        extraction_time_ms=per_page_time_ms,
                        estimated_cost_usd=per_page_cost,
                        input_tokens=per_page_input_tokens,
                        output_tokens=per_page_output_tokens,
                    ))

                    if current_page <= start_page + num_pages:
                        current_page += 1

        # Fallback: split evenly if no markers found
        if len(pages) != num_pages:
            lines = response_text.split("\n")
            lines_per_page = max(1, len(lines) // num_pages)

            pages = []
            for i in range(num_pages):
                start_line = i * lines_per_page
                end_line = start_line + lines_per_page if i < num_pages - 1 else len(lines)
                page_text = "\n".join(lines[start_line:end_line])

                # Parse tables from markdown
                page_tables = create_table_extractions(page_text, start_page + i + 1)

                pages.append(PageExtraction(
                    page_number=start_page + i + 1,
                    text=self._markdown_to_plain(page_text),
                    markdown=page_text,
                    tables=page_tables,
                    extraction_time_ms=per_page_time_ms,
                    estimated_cost_usd=per_page_cost,
                    input_tokens=per_page_input_tokens,
                    output_tokens=per_page_output_tokens,
                ))

        return pages

    def _markdown_to_plain(self, markdown: str) -> str:
        """Convert markdown to plain text."""
        import re

        text = re.sub(r"^#+\s+", "", markdown, flags=re.MULTILINE)
        text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
        text = re.sub(r"\*([^*]+)\*", r"\1", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

        return text

    def extract_page(self, pdf_path: Path, page_number: int) -> PageExtraction:
        """Extract a single page."""
        images = pdf_to_images(pdf_path, dpi=self.image_dpi, page_range=(page_number, page_number))
        pages, _, _ = self._process_batch(images, page_number - 1)
        return pages[0] if pages else PageExtraction(page_number=page_number, text="", error="No content extracted")
