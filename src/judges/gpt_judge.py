"""J01: GPT-5.2 judge with thinking/reasoning capability."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import structlog

from ..models.judgment import DimensionScore, PageJudgment
from ..models.extraction import PageExtraction
from ..utils.pdf_utils import image_to_base64
from .base import BaseJudge

logger = structlog.get_logger()


# JSON schema for structured output
EVALUATION_SCHEMA = {
    "type": "object",
    "properties": {
        "text_completeness": {
            "type": "object",
            "properties": {
                "score": {"type": "integer", "minimum": 1, "maximum": 10},
                "reasoning": {"type": "string"}
            },
            "required": ["score", "reasoning"]
        },
        "text_accuracy": {
            "type": "object",
            "properties": {
                "score": {"type": "integer", "minimum": 1, "maximum": 10},
                "reasoning": {"type": "string"}
            },
            "required": ["score", "reasoning"]
        },
        "table_extraction": {
            "type": "object",
            "properties": {
                "score": {"type": "integer", "minimum": 1, "maximum": 10},
                "is_na": {"type": "boolean"},
                "reasoning": {"type": "string"}
            },
            "required": ["score", "reasoning"]
        },
        "layout_understanding": {
            "type": "object",
            "properties": {
                "score": {"type": "integer", "minimum": 1, "maximum": 10},
                "reasoning": {"type": "string"}
            },
            "required": ["score", "reasoning"]
        },
        "structure_bonus": {
            "type": "object",
            "properties": {
                "score": {"type": "integer", "minimum": 0, "maximum": 3},
                "reasoning": {"type": "string"}
            },
            "required": ["score", "reasoning"]
        },
        "overall_reasoning": {"type": "string"}
    },
    "required": [
        "text_completeness",
        "text_accuracy",
        "table_extraction",
        "layout_understanding",
        "structure_bonus",
        "overall_reasoning"
    ]
}


class GPTJudge(BaseJudge):
    """Judge using GPT-5.2 with thinking/reasoning capability."""

    JUDGE_ID = "J01"
    JUDGE_NAME = "GPT-5.2 Judge"
    PROVIDER = "openai"
    MODEL = "gpt-5.2"

    # Cross-judge rules: GPT cannot judge GPT extractions
    EXCLUDED_EXTRACTORS = ["E07"]  # GPT-5.2 extractor

    # Pricing (GPT-5.2 as of 2025)
    INPUT_COST_PER_1K = 0.00175   # $1.75 per 1M input tokens
    OUTPUT_COST_PER_1K = 0.014    # $14 per 1M output tokens

    # Valid reasoning effort levels
    VALID_REASONING_EFFORTS = ["none", "low", "medium", "high", "xhigh"]

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        excluded_extractors: Optional[list[str]] = None,
        reduced_weight_extractors: Optional[list[str]] = None,
    ):
        super().__init__(config, excluded_extractors, reduced_weight_extractors)

        self.api_key = self.config.get("api_key") or os.environ.get("OPENAI_API_KEY")
        self.model = self.config.get("model", "gpt-5.2")

        # Reasoning effort for judging - use high for thorough evaluation
        self.reasoning_effort = self.config.get("reasoning_effort", "high")
        if self.reasoning_effort not in self.VALID_REASONING_EFFORTS:
            self.reasoning_effort = "high"

        if not self.api_key:
            logger.warning("OPENAI_API_KEY not set")

        self._client = None
        self._prompt = self._load_prompt()

    def _get_client(self):
        """Get or create OpenAI client."""
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key)
        return self._client

    def judge_page(
        self,
        page: PageExtraction,
        reference_image_path: Optional[Path] = None,
        anon_id: str = "",
    ) -> PageJudgment:
        """Judge a single page extraction using GPT-5.2 with reasoning."""
        client = self._get_client()

        # Build message content
        content: list[dict] = []

        # Add reference image if available
        if reference_image_path and reference_image_path.exists():
            from PIL import Image
            img = Image.open(reference_image_path)
            base64_img = image_to_base64(img)

            content.append({
                "type": "text",
                "text": "## Reference Document Image\nThis is the original page that was processed:",
            })
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{base64_img}",
                    "detail": "high",
                },
            })

        # Add extracted text
        extracted_text = page.markdown or page.text
        content.append({
            "type": "text",
            "text": f"## Extracted Text\nThis is the OCR extraction to evaluate:\n\n```\n{extracted_text}\n```",
        })

        # Add structured table data if available
        if page.tables:
            table_info = self._format_tables_for_evaluation(page.tables)
            content.append({
                "type": "text",
                "text": f"\n\n## Extracted Tables (Structured Data)\n{table_info}",
            })

        # Add evaluation prompt
        content.append({
            "type": "text",
            "text": f"\n\n{self._prompt}",
        })

        try:
            # Make API call with JSON schema and reasoning
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": content}],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "ocr_evaluation",
                        "schema": EVALUATION_SCHEMA,
                        "strict": True,
                    },
                },
                reasoning_effort=self.reasoning_effort,
            )

            # Parse response
            response_text = response.choices[0].message.content or "{}"
            evaluation = json.loads(response_text)

            input_tokens = response.usage.prompt_tokens if response.usage else 0
            output_tokens = response.usage.completion_tokens if response.usage else 0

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
                "GPT-5.2 judging failed",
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
