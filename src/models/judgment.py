"""Data models for LLM judge evaluations."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
import json
from pathlib import Path


@dataclass
class DimensionScore:
    """Score for a single evaluation dimension."""
    dimension: str
    score: float
    max_score: float
    reasoning: str
    is_na: bool = False  # True if dimension not applicable (e.g., no tables)

    def to_dict(self) -> dict:
        return {
            "dimension": self.dimension,
            "score": self.score,
            "max_score": self.max_score,
            "reasoning": self.reasoning,
            "is_na": self.is_na,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DimensionScore":
        return cls(**data)


@dataclass
class PageJudgment:
    """Judgment for a single page."""
    page_number: int
    anon_id: str
    judge_id: str

    # Dimension scores
    dimension_scores: list[DimensionScore] = field(default_factory=list)

    # Overall
    overall_score: float = 0.0
    overall_reasoning: str = ""

    # Metadata
    judged_at: datetime = field(default_factory=datetime.now)
    model_used: str = ""
    input_tokens: int = 0
    output_tokens: int = 0

    # Raw response
    raw_response: Optional[dict] = None

    def __post_init__(self):
        if self.dimension_scores and self.overall_score == 0.0:
            # Calculate weighted score
            valid_scores = [s for s in self.dimension_scores if not s.is_na]
            if valid_scores:
                self.overall_score = sum(s.score for s in valid_scores) / len(valid_scores)

    def to_dict(self) -> dict:
        return {
            "page_number": self.page_number,
            "anon_id": self.anon_id,
            "judge_id": self.judge_id,
            "dimension_scores": [d.to_dict() for d in self.dimension_scores],
            "overall_score": self.overall_score,
            "overall_reasoning": self.overall_reasoning,
            "judged_at": self.judged_at.isoformat(),
            "model_used": self.model_used,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "raw_response": self.raw_response,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PageJudgment":
        data = data.copy()
        data["dimension_scores"] = [DimensionScore.from_dict(d) for d in data.get("dimension_scores", [])]
        if isinstance(data.get("judged_at"), str):
            data["judged_at"] = datetime.fromisoformat(data["judged_at"])
        return cls(**data)

    def save(self, path: Path) -> None:
        """Save judgment to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: Path) -> "PageJudgment":
        """Load judgment from JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


@dataclass
class ExtractorJudgment:
    """All judgments for a single extractor from a single judge."""
    extractor_id: str
    anon_id: str
    judge_id: str
    document_name: str

    # Page judgments
    page_judgments: list[PageJudgment] = field(default_factory=list)

    # Aggregated scores
    mean_overall_score: float = 0.0
    dimension_means: dict[str, float] = field(default_factory=dict)

    # Metadata
    total_pages: int = 0
    successful_judgments: int = 0
    failed_pages: list[int] = field(default_factory=list)

    # Timing and cost
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    estimated_cost_usd: float = 0.0

    def __post_init__(self):
        if self.page_judgments:
            self._compute_aggregates()

    def _compute_aggregates(self):
        """Compute aggregated scores from page judgments."""
        self.total_pages = len(self.page_judgments)
        self.successful_judgments = sum(1 for j in self.page_judgments if j.dimension_scores)

        if self.successful_judgments > 0:
            # Mean overall score
            valid_judgments = [j for j in self.page_judgments if j.dimension_scores]
            self.mean_overall_score = sum(j.overall_score for j in valid_judgments) / len(valid_judgments)

            # Mean per dimension
            dimension_scores: dict[str, list[float]] = {}
            for judgment in valid_judgments:
                for dim_score in judgment.dimension_scores:
                    if not dim_score.is_na:
                        if dim_score.dimension not in dimension_scores:
                            dimension_scores[dim_score.dimension] = []
                        dimension_scores[dim_score.dimension].append(dim_score.score)

            self.dimension_means = {
                dim: sum(scores) / len(scores)
                for dim, scores in dimension_scores.items()
                if scores
            }

        # Token counts
        self.total_input_tokens = sum(j.input_tokens for j in self.page_judgments)
        self.total_output_tokens = sum(j.output_tokens for j in self.page_judgments)

    def to_dict(self) -> dict:
        return {
            "extractor_id": self.extractor_id,
            "anon_id": self.anon_id,
            "judge_id": self.judge_id,
            "document_name": self.document_name,
            "page_judgments": [j.to_dict() for j in self.page_judgments],
            "mean_overall_score": self.mean_overall_score,
            "dimension_means": self.dimension_means,
            "total_pages": self.total_pages,
            "successful_judgments": self.successful_judgments,
            "failed_pages": self.failed_pages,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ExtractorJudgment":
        data = data.copy()
        data["page_judgments"] = [PageJudgment.from_dict(j) for j in data.get("page_judgments", [])]
        return cls(**data)
