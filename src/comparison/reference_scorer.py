"""Reference Scorer: Aggregate comparison scores with Landing AI = 100."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import structlog

from ..models.extraction import FullExtractionResult, PageExtraction
from .metrics import TextMetrics, TableMetrics, compute_text_metrics, compute_table_metrics
from .reference_judge import ComparisonResult, ReferenceJudge

logger = structlog.get_logger()


@dataclass
class PageReferenceScore:
    """Reference comparison score for a single page."""

    page_number: int
    extractor_id: str

    # Automated metrics scores (0-100)
    text_metrics_score: float = 0.0
    table_metrics_score: float = 0.0

    # LLM comparison score (0-100)
    llm_comparison_score: float = 0.0

    # Combined final score (0-100)
    final_score: float = 0.0

    # Individual metrics for analysis
    text_metrics: Optional[TextMetrics] = None
    table_metrics: Optional[TableMetrics] = None
    llm_result: Optional[ComparisonResult] = None

    # Timing and cost
    comparison_time_ms: float = 0.0
    estimated_cost_usd: float = 0.0

    def to_dict(self) -> dict:
        return {
            "page_number": self.page_number,
            "extractor_id": self.extractor_id,
            "text_metrics_score": self.text_metrics_score,
            "table_metrics_score": self.table_metrics_score,
            "llm_comparison_score": self.llm_comparison_score,
            "final_score": self.final_score,
            "comparison_time_ms": self.comparison_time_ms,
            "estimated_cost_usd": self.estimated_cost_usd,
        }


@dataclass
class ExtractorReferenceScore:
    """Reference comparison score for an extractor."""

    extractor_id: str
    extractor_name: str
    rank: int = 0

    # Final score (0-100, Landing AI = 100)
    final_score: float = 0.0

    # Component scores
    mean_text_metrics: float = 0.0
    mean_table_metrics: float = 0.0
    mean_llm_score: float = 0.0

    # Per-page scores
    page_scores: list[PageReferenceScore] = field(default_factory=list)

    # Statistics
    score_std_dev: float = 0.0
    min_page_score: float = 0.0
    max_page_score: float = 0.0
    median_page_score: float = 0.0

    # Metadata
    total_pages: int = 0
    successful_comparisons: int = 0

    # Cost and timing
    total_comparison_time_ms: float = 0.0
    total_comparison_cost_usd: float = 0.0

    # Flags
    is_reference: bool = False  # True for Landing AI

    def to_dict(self) -> dict:
        return {
            "extractor_id": self.extractor_id,
            "extractor_name": self.extractor_name,
            "rank": self.rank,
            "final_score": self.final_score,
            "mean_text_metrics": self.mean_text_metrics,
            "mean_table_metrics": self.mean_table_metrics,
            "mean_llm_score": self.mean_llm_score,
            "page_scores": [p.to_dict() for p in self.page_scores],
            "score_std_dev": self.score_std_dev,
            "min_page_score": self.min_page_score,
            "max_page_score": self.max_page_score,
            "median_page_score": self.median_page_score,
            "total_pages": self.total_pages,
            "successful_comparisons": self.successful_comparisons,
            "total_comparison_time_ms": self.total_comparison_time_ms,
            "total_comparison_cost_usd": self.total_comparison_cost_usd,
            "is_reference": self.is_reference,
        }


@dataclass
class ReferenceBenchmarkResults:
    """Complete reference benchmark results."""

    run_id: str
    benchmark_name: str = "Reference Benchmark (vs Landing AI)"
    reference_extractor_id: str = "E06"
    reference_extractor_name: str = "Landing AI"

    # Rankings (Landing AI always #1 with score 100)
    rankings: list[ExtractorReferenceScore] = field(default_factory=list)

    # Metadata
    total_pages: int = 0
    extractors_compared: int = 0

    # Configuration
    weights: dict[str, float] = field(default_factory=dict)

    # Timing
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    total_runtime_seconds: float = 0.0

    # Costs
    total_comparison_cost_usd: float = 0.0

    def get_winner(self) -> Optional[ExtractorReferenceScore]:
        """Get highest-scoring non-reference extractor."""
        non_ref = [r for r in self.rankings if not r.is_reference]
        if non_ref:
            return min(non_ref, key=lambda x: x.rank)
        return None

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "benchmark_name": self.benchmark_name,
            "reference_extractor_id": self.reference_extractor_id,
            "reference_extractor_name": self.reference_extractor_name,
            "rankings": [r.to_dict() for r in self.rankings],
            "total_pages": self.total_pages,
            "extractors_compared": self.extractors_compared,
            "weights": self.weights,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "total_runtime_seconds": self.total_runtime_seconds,
            "total_comparison_cost_usd": self.total_comparison_cost_usd,
        }


class ReferenceScorer:
    """
    Score extractions against a reference (Landing AI).

    Landing AI gets a score of 100 by definition.
    All other extractors are scored based on similarity to Landing AI.
    """

    # Default weights for combining scores
    DEFAULT_WEIGHTS = {
        "text_metrics": 0.30,  # Automated text comparison
        "table_metrics": 0.10,  # Automated table comparison
        "llm_comparison": 0.60,  # GPT-5.2 semantic comparison
    }

    def __init__(
        self,
        reference_extractor_id: str = "E06",
        weights: Optional[dict[str, float]] = None,
        judge_config: Optional[dict[str, Any]] = None,
    ):
        """
        Initialize reference scorer.

        Args:
            reference_extractor_id: ID of reference extractor (default: E06 = Landing AI)
            weights: Weights for combining scores (default: 30% auto text, 10% auto table, 60% LLM)
            judge_config: Configuration for reference judge
        """
        self.reference_extractor_id = reference_extractor_id
        self.weights = weights or self.DEFAULT_WEIGHTS.copy()
        self.judge = ReferenceJudge(judge_config)

        # Normalize weights
        total_weight = sum(self.weights.values())
        if total_weight != 1.0:
            self.weights = {k: v / total_weight for k, v in self.weights.items()}

    def score_page(
        self,
        reference_page: PageExtraction,
        candidate_page: PageExtraction,
        extractor_id: str,
        use_llm: bool = True,
    ) -> PageReferenceScore:
        """
        Score a single page against the reference.

        Args:
            reference_page: Reference page (Landing AI)
            candidate_page: Candidate page to compare
            extractor_id: ID of candidate extractor
            use_llm: Whether to use LLM comparison (default: True)

        Returns:
            PageReferenceScore with detailed comparison
        """
        # Compute automated text metrics
        ref_text = reference_page.markdown or reference_page.text or ""
        cand_text = candidate_page.markdown or candidate_page.text or ""

        text_metrics = compute_text_metrics(ref_text, cand_text)

        # Compute automated table metrics
        ref_tables = [t.to_dict() if hasattr(t, "to_dict") else t.__dict__ for t in reference_page.tables]
        cand_tables = [t.to_dict() if hasattr(t, "to_dict") else t.__dict__ for t in candidate_page.tables]

        table_metrics = compute_table_metrics(ref_tables, cand_tables)

        # LLM comparison (if enabled)
        llm_result = None
        llm_score = 0.0
        comparison_time_ms = 0.0
        comparison_cost = 0.0

        if use_llm:
            llm_result = self.judge.compare_page(
                reference_page,
                candidate_page,
                extractor_id,
            )
            llm_score = llm_result.llm_overall_score
            comparison_time_ms = llm_result.comparison_time_ms
            comparison_cost = self.judge.calculate_cost(
                llm_result.input_tokens,
                llm_result.output_tokens,
            )

        # Combine scores with weights
        final_score = (
            self.weights.get("text_metrics", 0.3) * text_metrics.combined_score +
            self.weights.get("table_metrics", 0.1) * table_metrics.combined_score +
            self.weights.get("llm_comparison", 0.6) * llm_score
        )

        return PageReferenceScore(
            page_number=candidate_page.page_number,
            extractor_id=extractor_id,
            text_metrics_score=text_metrics.combined_score,
            table_metrics_score=table_metrics.combined_score,
            llm_comparison_score=llm_score,
            final_score=final_score,
            text_metrics=text_metrics,
            table_metrics=table_metrics,
            llm_result=llm_result,
            comparison_time_ms=comparison_time_ms,
            estimated_cost_usd=comparison_cost,
        )

    def score_extractor(
        self,
        reference_extraction: FullExtractionResult,
        candidate_extraction: FullExtractionResult,
        use_llm: bool = True,
    ) -> ExtractorReferenceScore:
        """
        Score an extractor's full extraction against the reference.

        Args:
            reference_extraction: Reference extraction (Landing AI)
            candidate_extraction: Candidate extraction to compare
            use_llm: Whether to use LLM comparison

        Returns:
            ExtractorReferenceScore with aggregated scores
        """
        extractor_id = candidate_extraction.extractor_id
        extractor_name = candidate_extraction.extractor_name

        # Compare page by page
        page_scores: list[PageReferenceScore] = []
        total_time = 0.0
        total_cost = 0.0

        ref_pages = {p.page_number: p for p in reference_extraction.pages}

        for cand_page in candidate_extraction.pages:
            ref_page = ref_pages.get(cand_page.page_number)

            if ref_page:
                page_score = self.score_page(
                    ref_page,
                    cand_page,
                    extractor_id,
                    use_llm,
                )
                page_scores.append(page_score)
                total_time += page_score.comparison_time_ms
                total_cost += page_score.estimated_cost_usd

                logger.debug(
                    "Page comparison complete",
                    page=cand_page.page_number,
                    extractor=extractor_id,
                    score=page_score.final_score,
                )
            else:
                logger.warning(
                    "Reference page not found",
                    page=cand_page.page_number,
                    extractor=extractor_id,
                )

        # Calculate aggregate scores
        if page_scores:
            final_scores = [p.final_score for p in page_scores]
            text_scores = [p.text_metrics_score for p in page_scores]
            table_scores = [p.table_metrics_score for p in page_scores]
            llm_scores = [p.llm_comparison_score for p in page_scores]

            final_score = statistics.mean(final_scores)
            mean_text = statistics.mean(text_scores)
            mean_table = statistics.mean(table_scores)
            mean_llm = statistics.mean(llm_scores) if use_llm else 0.0

            std_dev = statistics.stdev(final_scores) if len(final_scores) > 1 else 0.0
            min_score = min(final_scores)
            max_score = max(final_scores)
            median_score = statistics.median(final_scores)
        else:
            final_score = 0.0
            mean_text = 0.0
            mean_table = 0.0
            mean_llm = 0.0
            std_dev = 0.0
            min_score = 0.0
            max_score = 0.0
            median_score = 0.0

        return ExtractorReferenceScore(
            extractor_id=extractor_id,
            extractor_name=extractor_name,
            final_score=final_score,
            mean_text_metrics=mean_text,
            mean_table_metrics=mean_table,
            mean_llm_score=mean_llm,
            page_scores=page_scores,
            score_std_dev=std_dev,
            min_page_score=min_score,
            max_page_score=max_score,
            median_page_score=median_score,
            total_pages=len(candidate_extraction.pages),
            successful_comparisons=len(page_scores),
            total_comparison_time_ms=total_time,
            total_comparison_cost_usd=total_cost,
            is_reference=False,
        )

    def score_all(
        self,
        extractions: dict[str, FullExtractionResult],
        run_id: str,
        use_llm: bool = True,
    ) -> ReferenceBenchmarkResults:
        """
        Score all extractions against the reference.

        Args:
            extractions: Dict mapping extractor_id to extraction result
            run_id: Unique run identifier
            use_llm: Whether to use LLM comparison

        Returns:
            ReferenceBenchmarkResults with all scores
        """
        started_at = datetime.now()

        # Get reference extraction
        reference = extractions.get(self.reference_extractor_id)
        if not reference:
            raise ValueError(f"Reference extractor {self.reference_extractor_id} not found in extractions")

        logger.info(
            "Starting reference benchmark",
            reference=self.reference_extractor_id,
            extractors=len(extractions),
            pages=len(reference.pages),
        )

        # Create reference score (always 100)
        reference_score = ExtractorReferenceScore(
            extractor_id=self.reference_extractor_id,
            extractor_name=reference.extractor_name,
            rank=1,
            final_score=100.0,
            mean_text_metrics=100.0,
            mean_table_metrics=100.0,
            mean_llm_score=100.0,
            total_pages=len(reference.pages),
            successful_comparisons=len(reference.pages),
            is_reference=True,
        )

        # Score all other extractors
        scores: list[ExtractorReferenceScore] = [reference_score]
        total_cost = 0.0

        for extractor_id, extraction in extractions.items():
            if extractor_id == self.reference_extractor_id:
                continue

            logger.info(
                "Comparing extractor to reference",
                extractor=extractor_id,
                reference=self.reference_extractor_id,
            )

            score = self.score_extractor(reference, extraction, use_llm)
            scores.append(score)
            total_cost += score.total_comparison_cost_usd

            logger.info(
                "Extractor comparison complete",
                extractor=extractor_id,
                score=score.final_score,
            )

        # Sort by final score (descending) and assign ranks
        scores.sort(key=lambda s: s.final_score, reverse=True)
        for i, score in enumerate(scores, 1):
            score.rank = i

        completed_at = datetime.now()

        return ReferenceBenchmarkResults(
            run_id=run_id,
            reference_extractor_id=self.reference_extractor_id,
            reference_extractor_name=reference.extractor_name,
            rankings=scores,
            total_pages=len(reference.pages),
            extractors_compared=len(scores),
            weights=self.weights,
            started_at=started_at,
            completed_at=completed_at,
            total_runtime_seconds=(completed_at - started_at).total_seconds(),
            total_comparison_cost_usd=total_cost,
        )
