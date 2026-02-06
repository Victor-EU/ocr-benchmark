"""Reference Judge: GPT-5.2 comparison against Landing AI reference."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import structlog

from ..models.extraction import PageExtraction

logger = structlog.get_logger()


# JSON schema for structured comparison output
COMPARISON_SCHEMA = {
    "type": "object",
    "properties": {
        "text_similarity": {
            "type": "object",
            "properties": {
                "score": {"type": "integer"},
                "missing_content": {"type": "string"},
                "extra_content": {"type": "string"},
                "reasoning": {"type": "string"}
            },
            "required": ["score", "missing_content", "extra_content", "reasoning"],
            "additionalProperties": False
        },
        "accuracy": {
            "type": "object",
            "properties": {
                "score": {"type": "integer"},
                "errors_found": {"type": "array", "items": {"type": "string"}},
                "reasoning": {"type": "string"}
            },
            "required": ["score", "errors_found", "reasoning"],
            "additionalProperties": False
        },
        "table_match": {
            "type": "object",
            "properties": {
                "score": {"type": "integer"},
                "is_na": {"type": "boolean"},
                "structure_match": {"type": "boolean"},
                "data_match": {"type": "boolean"},
                "reasoning": {"type": "string"}
            },
            "required": ["score", "is_na", "structure_match", "data_match", "reasoning"],
            "additionalProperties": False
        },
        "structure_similarity": {
            "type": "object",
            "properties": {
                "score": {"type": "integer"},
                "layout_preserved": {"type": "boolean"},
                "formatting_match": {"type": "boolean"},
                "reasoning": {"type": "string"}
            },
            "required": ["score", "layout_preserved", "formatting_match", "reasoning"],
            "additionalProperties": False
        },
        "semantic_equivalence": {
            "type": "object",
            "properties": {
                "score": {"type": "integer"},
                "meaning_preserved": {"type": "boolean"},
                "hallucinations_detected": {"type": "boolean"},
                "reasoning": {"type": "string"}
            },
            "required": ["score", "meaning_preserved", "hallucinations_detected", "reasoning"],
            "additionalProperties": False
        },
        "overall_similarity_score": {"type": "integer"},
        "overall_reasoning": {"type": "string"}
    },
    "required": [
        "text_similarity",
        "accuracy",
        "table_match",
        "structure_similarity",
        "semantic_equivalence",
        "overall_similarity_score",
        "overall_reasoning"
    ],
    "additionalProperties": False
}


@dataclass
class ComparisonResult:
    """Result of comparing a page against the reference."""

    page_number: int
    extractor_id: str

    # Dimension scores (0-100)
    text_similarity: float = 0.0
    accuracy: float = 0.0
    table_match: float = 0.0
    structure_similarity: float = 0.0
    semantic_equivalence: float = 0.0

    # Overall LLM score (0-100)
    llm_overall_score: float = 0.0

    # Flags
    table_na: bool = False
    hallucinations_detected: bool = False
    meaning_preserved: bool = True

    # Detailed feedback
    missing_content: str = ""
    extra_content: str = ""
    errors_found: list[str] = field(default_factory=list)
    overall_reasoning: str = ""

    # Metadata
    model_used: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    comparison_time_ms: float = 0.0

    # Raw response
    raw_response: Optional[dict] = None

    def to_dict(self) -> dict:
        return {
            "page_number": self.page_number,
            "extractor_id": self.extractor_id,
            "text_similarity": self.text_similarity,
            "accuracy": self.accuracy,
            "table_match": self.table_match,
            "structure_similarity": self.structure_similarity,
            "semantic_equivalence": self.semantic_equivalence,
            "llm_overall_score": self.llm_overall_score,
            "table_na": self.table_na,
            "hallucinations_detected": self.hallucinations_detected,
            "meaning_preserved": self.meaning_preserved,
            "missing_content": self.missing_content,
            "extra_content": self.extra_content,
            "errors_found": self.errors_found,
            "overall_reasoning": self.overall_reasoning,
            "model_used": self.model_used,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "comparison_time_ms": self.comparison_time_ms,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ComparisonResult":
        data = data.copy()
        data.pop("raw_response", None)
        return cls(**data)


class ReferenceJudge:
    """
    Judge that compares extractions against a reference (Landing AI).

    Uses GPT-5.2 with thinking to evaluate how similar each extraction
    is to the reference extraction.
    """

    JUDGE_ID = "REF_JUDGE"
    JUDGE_NAME = "Reference Comparison Judge"
    MODEL = "gpt-5.2"

    # Pricing (GPT-5.2)
    INPUT_COST_PER_1K = 0.00175
    OUTPUT_COST_PER_1K = 0.014

    # Valid reasoning effort levels
    VALID_REASONING_EFFORTS = ["none", "low", "medium", "high", "xhigh"]

    def __init__(self, config: dict[str, Any] | None = None):
        """
        Initialize reference judge.

        Args:
            config: Judge configuration including:
                - model: Model to use (default: gpt-5.2)
                - reasoning_effort: Thinking depth (default: high)
                - api_key: OpenAI API key (or from env)
        """
        self.config = config or {}

        self.api_key = self.config.get("api_key") or os.environ.get("OPENAI_API_KEY")
        self.model = self.config.get("model", "gpt-5.2")

        # Reasoning effort - use high for thorough comparison
        self.reasoning_effort = self.config.get("reasoning_effort", "high")
        if self.reasoning_effort not in self.VALID_REASONING_EFFORTS:
            self.reasoning_effort = "high"

        if not self.api_key:
            logger.warning("OPENAI_API_KEY not set for reference judge")

        self._client = None
        self._prompt = self._get_comparison_prompt()

    def _get_client(self):
        """Get or create OpenAI client."""
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key)
        return self._client

    def _get_comparison_prompt(self) -> str:
        """Get the comparison evaluation prompt."""
        return """You are an expert document comparison evaluator. Your task is to compare a CANDIDATE extraction against a REFERENCE extraction (which is considered the gold standard).

The REFERENCE extraction is from Landing AI and is treated as the correct/ideal output.
The CANDIDATE extraction is from another OCR system and should be evaluated based on how well it matches the reference.

## Evaluation Dimensions

For each dimension, score from 0-100 where:
- 100 = Perfect match to reference
- 80-99 = Very close match with minor differences
- 60-79 = Good match with some noticeable differences
- 40-59 = Moderate differences affecting quality
- 20-39 = Significant differences
- 0-19 = Major differences or missing content

### 1. Text Similarity (0-100)
How closely does the candidate's text match the reference?
- Exact character/word matches
- Identify any missing content from the reference
- Identify any extra content not in the reference

### 2. Accuracy (0-100)
How accurate is the candidate compared to the reference?
- Spelling/character accuracy
- Number accuracy
- Punctuation accuracy
- List specific errors found

### 3. Table Match (0-100)
How well do tables match the reference?
- Structure match (rows, columns)
- Header accuracy
- Cell data accuracy
- Mark as N/A if no tables in reference

### 4. Structure Similarity (0-100)
How well is the document structure preserved compared to reference?
- Heading hierarchy
- Paragraph breaks
- List formatting
- Reading order

### 5. Semantic Equivalence (0-100)
Does the candidate preserve the same meaning as the reference?
- Information completeness
- No hallucinated/fabricated content
- Key facts preserved

Provide your evaluation in the specified JSON format."""

    def compare_page(
        self,
        reference_page: PageExtraction,
        candidate_page: PageExtraction,
        extractor_id: str,
    ) -> ComparisonResult:
        """
        Compare a candidate page extraction against the reference.

        Args:
            reference_page: The reference extraction (Landing AI)
            candidate_page: The candidate extraction to compare
            extractor_id: ID of the candidate extractor

        Returns:
            ComparisonResult with detailed comparison scores
        """
        client = self._get_client()
        start_time = datetime.now()

        # Build message content
        content: list[dict] = []

        # Reference extraction
        ref_text = reference_page.markdown or reference_page.text
        content.append({
            "type": "text",
            "text": f"## REFERENCE EXTRACTION (Landing AI - Gold Standard)\n\n```\n{ref_text}\n```",
        })

        # Add reference tables if present
        if reference_page.tables:
            table_info = self._format_tables(reference_page.tables, "Reference")
            content.append({
                "type": "text",
                "text": f"\n\n## Reference Tables\n{table_info}",
            })

        # Candidate extraction
        cand_text = candidate_page.markdown or candidate_page.text
        content.append({
            "type": "text",
            "text": f"\n\n## CANDIDATE EXTRACTION (to evaluate)\n\n```\n{cand_text}\n```",
        })

        # Add candidate tables if present
        if candidate_page.tables:
            table_info = self._format_tables(candidate_page.tables, "Candidate")
            content.append({
                "type": "text",
                "text": f"\n\n## Candidate Tables\n{table_info}",
            })

        # Add evaluation prompt
        content.append({
            "type": "text",
            "text": f"\n\n{self._prompt}",
        })

        try:
            # Make API call with JSON schema and thinking
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": content}],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "reference_comparison",
                        "schema": COMPARISON_SCHEMA,
                        "strict": True,
                    },
                },
                reasoning_effort=self.reasoning_effort,
            )

            # Calculate timing
            elapsed_ms = (datetime.now() - start_time).total_seconds() * 1000

            # Parse response
            response_text = response.choices[0].message.content or "{}"
            evaluation = json.loads(response_text)

            input_tokens = response.usage.prompt_tokens if response.usage else 0
            output_tokens = response.usage.completion_tokens if response.usage else 0

            # Extract scores
            result = ComparisonResult(
                page_number=candidate_page.page_number,
                extractor_id=extractor_id,
                text_similarity=evaluation.get("text_similarity", {}).get("score", 0),
                accuracy=evaluation.get("accuracy", {}).get("score", 0),
                table_match=evaluation.get("table_match", {}).get("score", 0),
                structure_similarity=evaluation.get("structure_similarity", {}).get("score", 0),
                semantic_equivalence=evaluation.get("semantic_equivalence", {}).get("score", 0),
                llm_overall_score=evaluation.get("overall_similarity_score", 0),
                table_na=evaluation.get("table_match", {}).get("is_na", False),
                hallucinations_detected=evaluation.get("semantic_equivalence", {}).get("hallucinations_detected", False),
                meaning_preserved=evaluation.get("semantic_equivalence", {}).get("meaning_preserved", True),
                missing_content=evaluation.get("text_similarity", {}).get("missing_content", ""),
                extra_content=evaluation.get("text_similarity", {}).get("extra_content", ""),
                errors_found=evaluation.get("accuracy", {}).get("errors_found", []),
                overall_reasoning=evaluation.get("overall_reasoning", ""),
                model_used=self.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                comparison_time_ms=elapsed_ms,
                raw_response=evaluation,
            )

            return result

        except Exception as e:
            logger.error(
                "Reference comparison failed",
                page=candidate_page.page_number,
                extractor_id=extractor_id,
                error=str(e),
            )

            elapsed_ms = (datetime.now() - start_time).total_seconds() * 1000

            return ComparisonResult(
                page_number=candidate_page.page_number,
                extractor_id=extractor_id,
                overall_reasoning=f"Comparison failed: {str(e)}",
                model_used=self.model,
                comparison_time_ms=elapsed_ms,
            )

    def _format_tables(self, tables: list, label: str) -> str:
        """Format tables for display in prompt."""
        if not tables:
            return f"No tables in {label}."

        parts = []
        for i, table in enumerate(tables, 1):
            parts.append(f"### {label} Table {i}")

            if hasattr(table, "num_cols"):
                parts.append(f"- Columns: {table.num_cols}")
            if hasattr(table, "num_rows"):
                parts.append(f"- Rows: {table.num_rows}")

            headers = getattr(table, "headers", [])
            if headers:
                parts.append(f"- Headers: {headers}")

            rows = getattr(table, "rows", [])
            if rows:
                parts.append("- Data (first 3 rows):")
                for row_idx, row in enumerate(rows[:3]):
                    parts.append(f"  Row {row_idx + 1}: {row}")
                if len(rows) > 3:
                    parts.append(f"  ... ({len(rows) - 3} more rows)")

            markdown = getattr(table, "markdown", "")
            if markdown:
                parts.append(f"\nMarkdown:\n{markdown}")

            parts.append("")

        return "\n".join(parts)

    def calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost in USD."""
        return (
            (input_tokens / 1000 * self.INPUT_COST_PER_1K) +
            (output_tokens / 1000 * self.OUTPUT_COST_PER_1K)
        )
