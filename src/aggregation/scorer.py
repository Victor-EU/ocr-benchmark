"""Cross-judge weighted scoring."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import structlog

from ..config.loader import BenchmarkConfig, EvaluationConfig
from ..models.judgment import ExtractorJudgment, PageJudgment
from ..models.scores import (
    BenchmarkResults,
    ExtractorScore,
    DimensionBreakdown,
    PageScore,
)

logger = structlog.get_logger()


@dataclass
class JudgeWeight:
    """Weight configuration for a judge-extractor pair."""
    judge_id: str
    extractor_id: str
    weight: float
    reason: str


class CrossJudgeScorer:
    """Calculate final scores with cross-judge weighting."""

    def __init__(
        self,
        config: BenchmarkConfig,
        judge_weights: Optional[dict[str, dict[str, float]]] = None,
    ):
        """
        Initialize scorer.

        Args:
            config: Benchmark configuration
            judge_weights: Optional override for judge weights
                           Format: {judge_id: {extractor_id: weight}}
        """
        self.config = config
        self.evaluation_config = config.evaluation
        self.judge_weights = judge_weights or self._build_default_weights()

    def _build_default_weights(self) -> dict[str, dict[str, float]]:
        """Build default judge weights from config."""
        weights: dict[str, dict[str, float]] = {}

        for judge_key, judge_config in self.config.judges.items():
            judge_id = "J01" if "gpt" in judge_key.lower() else "J02"
            weights[judge_id] = {}

            # Set weights for all extractors
            for ext_key in self.config.extractors:
                ext_id = self.config.get_extractor_id(ext_key)

                if ext_id in judge_config.excluded_extractors:
                    weights[judge_id][ext_id] = 0.0
                elif ext_id in judge_config.reduced_weight_extractors:
                    weights[judge_id][ext_id] = 0.5
                else:
                    weights[judge_id][ext_id] = 1.0

        return weights

    def get_judge_weight(self, judge_id: str, extractor_id: str) -> float:
        """Get weight for a judge-extractor pair."""
        return self.judge_weights.get(judge_id, {}).get(extractor_id, 1.0)

    def calculate_page_score(
        self,
        page_judgments: dict[str, PageJudgment],  # judge_id -> judgment
        extractor_id: str,
        extraction_time_ms: float = 0.0,
        estimated_cost_usd: float = 0.0,
    ) -> PageScore:
        """
        Calculate weighted score for a single page.

        Args:
            page_judgments: Judgments from each judge
            extractor_id: Extractor being scored
            extraction_time_ms: Per-page extraction time in milliseconds
            estimated_cost_usd: Per-page extraction cost in USD

        Returns:
            PageScore with weighted scores and per-page metrics
        """
        if not page_judgments:
            return PageScore(
                page_number=0,
                extractor_id=extractor_id,
                overall_score=0.0,
            )

        # Get page number from first judgment
        page_number = next(iter(page_judgments.values())).page_number

        # Calculate weighted dimension scores
        dimension_scores: dict[str, float] = {}
        judge_weights_used: dict[str, float] = {}
        total_weight = 0.0

        for judge_id, judgment in page_judgments.items():
            weight = self.get_judge_weight(judge_id, extractor_id)
            if weight == 0:
                continue

            judge_weights_used[judge_id] = weight
            total_weight += weight

            for dim_score in judgment.dimension_scores:
                if dim_score.is_na:
                    continue

                dim_name = dim_score.dimension
                weighted_score = dim_score.score * weight

                if dim_name not in dimension_scores:
                    dimension_scores[dim_name] = 0.0
                dimension_scores[dim_name] += weighted_score

        # Normalize by total weight
        if total_weight > 0:
            for dim_name in dimension_scores:
                dimension_scores[dim_name] /= total_weight

        # Calculate overall score using dimension weights
        overall_score = 0.0
        for dim_name, dim_score in dimension_scores.items():
            dim_config = self.evaluation_config.dimensions.get(dim_name)
            if dim_config:
                # Normalize score to 0-1 range
                max_score = dim_config.scale[1]
                normalized = dim_score / max_score
                overall_score += normalized * dim_config.weight

        return PageScore(
            page_number=page_number,
            extractor_id=extractor_id,
            overall_score=overall_score,
            dimension_scores=dimension_scores,
            judge_weights=judge_weights_used,
            extraction_time_ms=extraction_time_ms,
            estimated_cost_usd=estimated_cost_usd,
        )

    def calculate_extractor_score(
        self,
        extractor_id: str,
        extractor_name: str,
        judgments: dict[str, ExtractorJudgment],  # judge_id -> judgment
        extraction_metadata: Optional[dict] = None,
        page_extractions: Optional[dict[int, dict]] = None,
    ) -> ExtractorScore:
        """
        Calculate final score for an extractor.

        Args:
            extractor_id: Extractor ID
            extractor_name: Human-readable name
            judgments: Judgments from each judge
            extraction_metadata: Optional metadata (timing, cost, etc.)
            page_extractions: Optional per-page extraction data
                              {page_number: {"extraction_time_ms": float, "estimated_cost_usd": float}}

        Returns:
            ExtractorScore with full breakdown
        """
        page_extractions = page_extractions or {}

        # Organize page judgments by page number
        pages_by_number: dict[int, dict[str, PageJudgment]] = {}

        for judge_id, ext_judgment in judgments.items():
            for page_judgment in ext_judgment.page_judgments:
                page_num = page_judgment.page_number
                if page_num not in pages_by_number:
                    pages_by_number[page_num] = {}
                pages_by_number[page_num][judge_id] = page_judgment

        # Calculate per-page scores
        page_scores: list[PageScore] = []
        for page_num in sorted(pages_by_number.keys()):
            page_judgments = pages_by_number[page_num]

            # Get per-page extraction metrics
            page_ext = page_extractions.get(page_num, {})
            extraction_time_ms = page_ext.get("extraction_time_ms", 0.0)
            estimated_cost_usd = page_ext.get("estimated_cost_usd", 0.0)

            page_score = self.calculate_page_score(
                page_judgments, extractor_id, extraction_time_ms, estimated_cost_usd
            )
            page_scores.append(page_score)

        # Calculate aggregate scores
        if page_scores:
            overall_scores = [p.overall_score for p in page_scores]
            final_score = statistics.mean(overall_scores)
            score_std_dev = statistics.stdev(overall_scores) if len(overall_scores) > 1 else 0.0
            min_score = min(overall_scores)
            max_score = max(overall_scores)
            median_score = statistics.median(overall_scores)
        else:
            final_score = 0.0
            score_std_dev = 0.0
            min_score = 0.0
            max_score = 0.0
            median_score = 0.0

        # Calculate dimension breakdown
        dimension_breakdown = self._calculate_dimension_breakdown(
            judgments, extractor_id
        )

        # Calculate judge contributions
        judge_weights_used: dict[str, float] = {}
        judge_raw_scores: dict[str, float] = {}

        for judge_id, ext_judgment in judgments.items():
            weight = self.get_judge_weight(judge_id, extractor_id)
            judge_weights_used[judge_id] = weight
            judge_raw_scores[judge_id] = ext_judgment.mean_overall_score

        # Normalize to 0-100 scale
        normalized_score = final_score * 100

        return ExtractorScore(
            extractor_id=extractor_id,
            extractor_name=extractor_name,
            rank=0,  # Will be set later
            final_score=final_score,
            normalized_score=normalized_score,
            dimension_breakdown=dimension_breakdown,
            page_scores=page_scores,
            judge_weights_used=judge_weights_used,
            judge_raw_scores=judge_raw_scores,
            score_std_dev=score_std_dev,
            min_page_score=min_score,
            max_page_score=max_score,
            median_page_score=median_score,
            processing_time_ms=extraction_metadata.get("processing_time_ms", 0) if extraction_metadata else 0,
            estimated_cost_usd=extraction_metadata.get("estimated_cost_usd", 0) if extraction_metadata else 0,
            success_rate=extraction_metadata.get("success_rate", 1.0) if extraction_metadata else 1.0,
        )

    def _calculate_dimension_breakdown(
        self,
        judgments: dict[str, ExtractorJudgment],
        extractor_id: str,
    ) -> list[DimensionBreakdown]:
        """Calculate breakdown by dimension."""
        # Aggregate scores per dimension across all judges
        dimension_scores: dict[str, dict[str, list[float]]] = {}  # dim -> judge_id -> scores

        for judge_id, ext_judgment in judgments.items():
            weight = self.get_judge_weight(judge_id, extractor_id)
            if weight == 0:
                continue

            for page_judgment in ext_judgment.page_judgments:
                for dim_score in page_judgment.dimension_scores:
                    if dim_score.is_na:
                        continue

                    dim_name = dim_score.dimension
                    if dim_name not in dimension_scores:
                        dimension_scores[dim_name] = {}
                    if judge_id not in dimension_scores[dim_name]:
                        dimension_scores[dim_name][judge_id] = []

                    dimension_scores[dim_name][judge_id].append(dim_score.score)

        # Calculate breakdown for each dimension
        breakdown: list[DimensionBreakdown] = []

        for dim_name, dim_config in self.evaluation_config.dimensions.items():
            judge_means: dict[str, float] = {}
            weighted_sum = 0.0
            total_weight = 0.0

            if dim_name in dimension_scores:
                for judge_id, scores in dimension_scores[dim_name].items():
                    if scores:
                        judge_mean = statistics.mean(scores)
                        judge_means[judge_id] = judge_mean

                        weight = self.get_judge_weight(judge_id, extractor_id)
                        weighted_sum += judge_mean * weight
                        total_weight += weight

            raw_score = weighted_sum / total_weight if total_weight > 0 else dim_config.na_value or 0
            weighted_score = (raw_score / dim_config.scale[1]) * dim_config.weight

            breakdown.append(DimensionBreakdown(
                dimension=dim_name,
                weight=dim_config.weight,
                raw_score=raw_score,
                weighted_score=weighted_score,
                judge_scores=judge_means,
            ))

        return breakdown

    def calculate_all_scores(
        self,
        all_judgments: dict[str, dict[str, ExtractorJudgment]],  # extractor_id -> judge_id -> judgment
        extractor_names: dict[str, str],
        extraction_metadata: Optional[dict[str, dict]] = None,
        all_page_extractions: Optional[dict[str, dict[int, dict]]] = None,
    ) -> list[ExtractorScore]:
        """
        Calculate scores for all extractors and rank them.

        Args:
            all_judgments: Judgments organized by extractor and judge
            extractor_names: Mapping of extractor_id to name
            extraction_metadata: Optional metadata per extractor
            all_page_extractions: Optional per-page extraction data per extractor
                                  {extractor_id: {page_number: {"extraction_time_ms": float, "estimated_cost_usd": float}}}

        Returns:
            List of ExtractorScore, sorted by rank (best first)
        """
        scores: list[ExtractorScore] = []
        all_page_extractions = all_page_extractions or {}

        for extractor_id, judgments in all_judgments.items():
            metadata = extraction_metadata.get(extractor_id) if extraction_metadata else None
            page_extractions = all_page_extractions.get(extractor_id)

            score = self.calculate_extractor_score(
                extractor_id=extractor_id,
                extractor_name=extractor_names.get(extractor_id, extractor_id),
                judgments=judgments,
                extraction_metadata=metadata,
                page_extractions=page_extractions,
            )
            scores.append(score)

        # Sort by final score (descending) and assign ranks
        scores.sort(key=lambda s: s.final_score, reverse=True)
        for i, score in enumerate(scores, 1):
            score.rank = i

        return scores

    def create_benchmark_results(
        self,
        run_id: str,
        scores: list[ExtractorScore],
        total_pages: int,
        started_at: Optional[datetime] = None,
        completed_at: Optional[datetime] = None,
    ) -> BenchmarkResults:
        """
        Create final benchmark results.

        Args:
            run_id: Unique run identifier
            scores: List of extractor scores
            total_pages: Total pages evaluated
            started_at: Benchmark start time
            completed_at: Benchmark completion time

        Returns:
            BenchmarkResults
        """
        # Calculate totals
        total_extraction_cost = sum(s.estimated_cost_usd for s in scores)
        total_judging_cost = 0.0  # Would need to track this separately

        # Calculate judge agreement
        agreement_score = self._calculate_judge_agreement(scores)

        return BenchmarkResults(
            run_id=run_id,
            benchmark_name=self.config.benchmark.name,
            benchmark_version=self.config.benchmark.version,
            document_name=self.config.document.source_pdf,
            rankings=scores,
            judge_agreement_score=agreement_score,
            total_pages=total_pages,
            judges_used=list(self.judge_weights.keys()),
            started_at=started_at,
            completed_at=completed_at,
            total_runtime_seconds=(completed_at - started_at).total_seconds() if started_at and completed_at else 0,
            total_extraction_cost_usd=total_extraction_cost,
            total_judging_cost_usd=total_judging_cost,
            total_cost_usd=total_extraction_cost + total_judging_cost,
        )

    def _calculate_judge_agreement(self, scores: list[ExtractorScore]) -> float:
        """Calculate agreement between judges (correlation)."""
        if not scores:
            return 0.0

        # Get scores from each judge for extractors they both evaluated
        j1_scores: list[float] = []
        j2_scores: list[float] = []

        for score in scores:
            if "J01" in score.judge_raw_scores and "J02" in score.judge_raw_scores:
                j1_scores.append(score.judge_raw_scores["J01"])
                j2_scores.append(score.judge_raw_scores["J02"])

        if len(j1_scores) < 2:
            return 1.0  # Not enough data

        # Calculate Pearson correlation
        try:
            mean1 = statistics.mean(j1_scores)
            mean2 = statistics.mean(j2_scores)

            num = sum((j1 - mean1) * (j2 - mean2) for j1, j2 in zip(j1_scores, j2_scores))
            den1 = sum((j1 - mean1) ** 2 for j1 in j1_scores) ** 0.5
            den2 = sum((j2 - mean2) ** 2 for j2 in j2_scores) ** 0.5

            if den1 * den2 == 0:
                return 1.0

            return num / (den1 * den2)
        except Exception:
            return 0.0
