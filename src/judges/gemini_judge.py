"""J02: Gemini 3 Pro judge with thinking capability."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import structlog

from ..models.judgment import DimensionScore, PageJudgment
from ..models.extraction import PageExtraction
from .base import BaseJudge

logger = structlog.get_logger()


class GeminiJudge(BaseJudge):
    """Judge using Gemini 3 Pro with thinking/reasoning capability.

    This is the PRIMARY judge for all extractions. Fast and cost-effective.

    Cross-judge considerations:
    - E09 uses gemini-3-pro-preview (different from gemini-3-pro judge)
    - E08/E11 use Gemini Flash models (different model class)
    - All can be judged, but same-family extractions get reduced weight
    """

    JUDGE_ID = "J01"  # Primary judge
    JUDGE_NAME = "Gemini 3 Pro Judge"
    PROVIDER = "google"
    MODEL = "gemini-3-pro"

    # No exclusions - gemini-3-pro (judge) != gemini-3-pro-preview (E09)
    EXCLUDED_EXTRACTORS = []
    # Same-family extractions get reduced weight in final scoring
    REDUCED_WEIGHT_EXTRACTORS = ["E08", "E09", "E11"]  # All Gemini extractors

    # Pricing (Gemini 3 Pro as of 2026)
    # $2.00 per 1M input tokens, $12.00 per 1M output tokens (up to 200K context)
    INPUT_COST_PER_1K = 0.002     # $2.00 per 1M input tokens
    OUTPUT_COST_PER_1K = 0.012    # $12.00 per 1M output tokens

    # Valid thinking levels for Gemini 3
    VALID_THINKING_LEVELS = ["none", "low", "medium", "high"]

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        excluded_extractors: Optional[list[str]] = None,
        reduced_weight_extractors: Optional[list[str]] = None,
    ):
        super().__init__(config, excluded_extractors, reduced_weight_extractors)

        self.api_key = self.config.get("api_key") or os.environ.get("GOOGLE_API_KEY")
        self.model = self.config.get("model", "gemini-3-pro")

        # Thinking level for judging - use high for thorough evaluation
        self.thinking_level = self.config.get("thinking_level", "high")
        if self.thinking_level not in self.VALID_THINKING_LEVELS:
            logger.warning(
                "Invalid thinking_level, using high",
                provided=self.thinking_level,
                valid=self.VALID_THINKING_LEVELS,
            )
            self.thinking_level = "high"

        if not self.api_key:
            logger.warning("GOOGLE_API_KEY not set")

        self._client = None
        self._prompt = self._load_prompt()

    def _get_client(self):
        """Get or create Gemini client."""
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def judge_page(
        self,
        page: PageExtraction,
        reference_image_path: Optional[Path] = None,
        anon_id: str = "",
    ) -> PageJudgment:
        """Judge a single page extraction."""
        client = self._get_client()

        from google.genai import types

        # Build content parts
        parts = []

        # Add reference image if available
        if reference_image_path and reference_image_path.exists():
            with open(reference_image_path, "rb") as f:
                image_data = f.read()

            parts.append(types.Part.from_text(
                "## Reference Document Image\nThis is the original page that was processed:"
            ))
            parts.append(types.Part.from_bytes(
                data=image_data,
                mime_type="image/png",
            ))

        # Add extracted text
        extracted_text = page.markdown or page.text
        parts.append(types.Part.from_text(
            f"## Extracted Text\nThis is the OCR extraction to evaluate:\n\n```\n{extracted_text}\n```"
        ))

        # Add structured table data if available
        if page.tables:
            table_info = self._format_tables_for_evaluation(page.tables)
            parts.append(types.Part.from_text(
                f"\n\n## Extracted Tables (Structured Data)\n{table_info}"
            ))

        # Add evaluation prompt with JSON instruction
        json_prompt = self._prompt + """

IMPORTANT: Respond ONLY with a valid JSON object. Do not include any text before or after the JSON.
The JSON must have this exact structure:
{
  "text_completeness": {"score": <1-10>, "reasoning": "<text>"},
  "text_accuracy": {"score": <1-10>, "reasoning": "<text>"},
  "table_extraction": {"score": <1-10>, "is_na": <true/false>, "reasoning": "<text>"},
  "layout_understanding": {"score": <1-10>, "reasoning": "<text>"},
  "structure_bonus": {"score": <0-3>, "reasoning": "<text>"},
  "overall_reasoning": "<text>"
}"""
        parts.append(types.Part.from_text(json_prompt))

        try:
            # Build generation config with thinking level
            gen_config = types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json",
            )

            # Add thinking_level for Gemini 3 models (controls reasoning depth)
            if "gemini-3" in self.model and self.thinking_level != "none":
                gen_config.thinking_level = self.thinking_level

            # Make API call
            response = client.models.generate_content(
                model=self.model,
                contents=[types.Content(parts=parts)],
                config=gen_config,
            )

            # Parse response
            response_text = response.text or "{}"

            # Clean up response if needed
            response_text = response_text.strip()
            if response_text.startswith("```json"):
                response_text = response_text[7:]
            if response_text.startswith("```"):
                response_text = response_text[3:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]

            evaluation = json.loads(response_text.strip())

            input_tokens = 0
            output_tokens = 0
            if hasattr(response, "usage_metadata"):
                input_tokens = response.usage_metadata.prompt_token_count or 0
                output_tokens = response.usage_metadata.candidates_token_count or 0

            # Create dimension scores
            dimension_scores = self._parse_evaluation(evaluation)

            return PageJudgment(
                page_number=page.page_number,
                anon_id=anon_id,
                judge_id=self.JUDGE_ID,
                dimension_scores=dimension_scores,
                overall_reasoning=evaluation.get("overall_reasoning", ""),
                model_used=self.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                raw_response=evaluation,
            )

        except Exception as e:
            logger.error(
                "Gemini judging failed",
                page=page.page_number,
                error=str(e),
            )
            return PageJudgment(
                page_number=page.page_number,
                anon_id=anon_id,
                judge_id=self.JUDGE_ID,
                overall_reasoning=f"Judging failed: {str(e)}",
                model_used=self.model,
            )

    def _format_tables_for_evaluation(self, tables: list) -> str:
        """Format structured table data for evaluation prompt."""
        if not tables:
            return "No structured tables extracted."

        parts = []
        for i, table in enumerate(tables, 1):
            parts.append(f"### Table {i}")
            parts.append(f"- Columns: {table.num_cols}")
            parts.append(f"- Rows: {table.num_rows}")

            if table.headers:
                parts.append(f"- Headers: {table.headers}")

            # Show first few rows of data for verification
            if table.rows:
                parts.append("- Sample data (first 3 rows):")
                for row_idx, row in enumerate(table.rows[:3]):
                    parts.append(f"  Row {row_idx + 1}: {row}")
                if len(table.rows) > 3:
                    parts.append(f"  ... ({len(table.rows) - 3} more rows)")

            if table.markdown:
                parts.append(f"\nMarkdown representation:\n{table.markdown}")

            parts.append("")

        return "\n".join(parts)

    def _parse_evaluation(self, evaluation: dict) -> list[DimensionScore]:
        """Parse evaluation dict into dimension scores."""
        scores = []

        dimension_mapping = {
            "text_completeness": ("text_completeness", 10),
            "text_accuracy": ("text_accuracy", 10),
            "table_extraction": ("table_extraction", 10),
            "layout_understanding": ("layout_understanding", 10),
            "structure_bonus": ("structure_bonus", 3),
        }

        for key, (dimension_name, max_score) in dimension_mapping.items():
            if key in evaluation:
                dim_data = evaluation[key]
                is_na = dim_data.get("is_na", False)

                scores.append(DimensionScore(
                    dimension=dimension_name,
                    score=dim_data.get("score", 0),
                    max_score=max_score,
                    reasoning=dim_data.get("reasoning", ""),
                    is_na=is_na,
                ))

        return scores
