"""Data models for final scores and benchmark results."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
import json
from pathlib import Path


@dataclass
class DimensionBreakdown:
    """Score breakdown for a single dimension."""
    dimension: str
    weight: float
    raw_score: float
    weighted_score: float
    judge_scores: dict[str, float] = field(default_factory=dict)  # judge_id -> score

    def to_dict(self) -> dict:
        return {
            "dimension": self.dimension,
            "weight": self.weight,
            "raw_score": self.raw_score,
            "weighted_score": self.weighted_score,
            "judge_scores": self.judge_scores,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DimensionBreakdown":
        return cls(**data)


@dataclass
class PageScore:
    """Score for a single page."""
    page_number: int
    extractor_id: str
    overall_score: float
    dimension_scores: dict[str, float] = field(default_factory=dict)
    judge_weights: dict[str, float] = field(default_factory=dict)  # Actual weights used

    # Per-page extraction metrics
    extraction_time_ms: float = 0.0
    estimated_cost_usd: float = 0.0

    def to_dict(self) -> dict:
        return {
            "page_number": self.page_number,
            "extractor_id": self.extractor_id,
            "overall_score": self.overall_score,
            "dimension_scores": self.dimension_scores,
            "judge_weights": self.judge_weights,
            "extraction_time_ms": self.extraction_time_ms,
            "estimated_cost_usd": self.estimated_cost_usd,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PageScore":
        data = data.copy()
        # Ensure per-page metrics have defaults for backwards compatibility
        data.setdefault("extraction_time_ms", 0.0)
        data.setdefault("estimated_cost_usd", 0.0)
        return cls(**data)


@dataclass
class ExtractorScore:
    """Final score for an extractor."""
    extractor_id: str
    extractor_name: str
    rank: int

    # Overall scores
    final_score: float
    normalized_score: float  # 0-100 scale

    # Dimension breakdown
    dimension_breakdown: list[DimensionBreakdown] = field(default_factory=list)

    # Per-page scores
    page_scores: list[PageScore] = field(default_factory=list)

    # Judge contributions
    judge_weights_used: dict[str, float] = field(default_factory=dict)
    judge_raw_scores: dict[str, float] = field(default_factory=dict)

    # Statistics
    score_std_dev: float = 0.0
    min_page_score: float = 0.0
    max_page_score: float = 0.0
    median_page_score: float = 0.0

    # Extraction metadata
    processing_time_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    success_rate: float = 1.0

    def to_dict(self) -> dict:
        return {
            "extractor_id": self.extractor_id,
            "extractor_name": self.extractor_name,
            "rank": self.rank,
            "final_score": self.final_score,
            "normalized_score": self.normalized_score,
            "dimension_breakdown": [d.to_dict() for d in self.dimension_breakdown],
            "page_scores": [p.to_dict() for p in self.page_scores],
            "judge_weights_used": self.judge_weights_used,
            "judge_raw_scores": self.judge_raw_scores,
            "score_std_dev": self.score_std_dev,
            "min_page_score": self.min_page_score,
            "max_page_score": self.max_page_score,
            "median_page_score": self.median_page_score,
            "processing_time_ms": self.processing_time_ms,
            "estimated_cost_usd": self.estimated_cost_usd,
            "success_rate": self.success_rate,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ExtractorScore":
        data = data.copy()
        data["dimension_breakdown"] = [DimensionBreakdown.from_dict(d) for d in data.get("dimension_breakdown", [])]
        data["page_scores"] = [PageScore.from_dict(p) for p in data.get("page_scores", [])]
        return cls(**data)


@dataclass
class BenchmarkResults:
    """Complete benchmark results."""
    run_id: str
    benchmark_name: str
    benchmark_version: str
    document_name: str

    # Rankings
    rankings: list[ExtractorScore] = field(default_factory=list)

    # Cross-judge analysis
    judge_agreement_score: float = 0.0  # Correlation between judges
    judge_bias_analysis: dict[str, Any] = field(default_factory=dict)

    # Metadata
    total_pages: int = 0
    extractors_evaluated: int = 0
    judges_used: list[str] = field(default_factory=list)

    # Timing
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    total_runtime_seconds: float = 0.0

    # Costs
    total_extraction_cost_usd: float = 0.0
    total_judging_cost_usd: float = 0.0
    total_cost_usd: float = 0.0

    def __post_init__(self):
        if self.rankings:
            self.extractors_evaluated = len(self.rankings)

    def get_winner(self) -> Optional[ExtractorScore]:
        """Get the highest-ranked extractor."""
        if self.rankings:
            return min(self.rankings, key=lambda x: x.rank)
        return None

    def get_extractor_score(self, extractor_id: str) -> Optional[ExtractorScore]:
        """Get score for a specific extractor."""
        for score in self.rankings:
            if score.extractor_id == extractor_id:
                return score
        return None

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "benchmark_name": self.benchmark_name,
            "benchmark_version": self.benchmark_version,
            "document_name": self.document_name,
            "rankings": [r.to_dict() for r in self.rankings],
            "judge_agreement_score": self.judge_agreement_score,
            "judge_bias_analysis": self.judge_bias_analysis,
            "total_pages": self.total_pages,
            "extractors_evaluated": self.extractors_evaluated,
            "judges_used": self.judges_used,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "total_runtime_seconds": self.total_runtime_seconds,
            "total_extraction_cost_usd": self.total_extraction_cost_usd,
            "total_judging_cost_usd": self.total_judging_cost_usd,
            "total_cost_usd": self.total_cost_usd,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BenchmarkResults":
        data = data.copy()
        data["rankings"] = [ExtractorScore.from_dict(r) for r in data.get("rankings", [])]
        if data.get("started_at"):
            data["started_at"] = datetime.fromisoformat(data["started_at"])
        if data.get("completed_at"):
            data["completed_at"] = datetime.fromisoformat(data["completed_at"])
        return cls(**data)

    def save(self, path: Path) -> None:
        """Save results to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: Path) -> "BenchmarkResults":
        """Load results from JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
