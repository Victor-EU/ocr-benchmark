"""Orchestrator for concurrent judging execution."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import structlog

from ..config.loader import BenchmarkConfig
from ..models.judgment import PageJudgment, ExtractorJudgment
from ..models.extraction import PageExtraction
from ..blinding.anonymizer import AnonymizedExtraction
from ..utils.rate_limiter import RateLimiterRegistry
from ..utils.checkpoint import CheckpointManager
from .base import BaseJudge
from .gpt_judge import GPTJudge
from .gemini_judge import GeminiJudge

logger = structlog.get_logger()


class JudgingOrchestrator:
    """Orchestrate judging with optimal concurrency and cross-judge rules."""

    def __init__(
        self,
        config: BenchmarkConfig,
        reference_images_dir: Optional[Path] = None,
        checkpoint_manager: Optional[CheckpointManager] = None,
    ):
        """
        Initialize judging orchestrator.

        Args:
            config: Benchmark configuration
            reference_images_dir: Directory containing reference page images
            checkpoint_manager: Optional checkpoint manager for resume support
        """
        self.config = config
        self.reference_images_dir = reference_images_dir
        self.checkpoint_manager = checkpoint_manager

        # Initialize judges
        self.judges = self._setup_judges()

        # Thread pool for concurrent judging
        self.executor = ThreadPoolExecutor(
            max_workers=config.execution.judge_parallel
        )

        # Rate limiters
        self.rate_limiters = self._setup_rate_limiters()

    def _setup_judges(self) -> dict[str, BaseJudge]:
        """Setup judges from config."""
        judges: dict[str, BaseJudge] = {}

        judge_configs = self.config.get_enabled_judges()

        for judge_key, judge_config in judge_configs.items():
            if "gpt" in judge_key.lower():
                # GPT judge config includes model and reasoning_effort
                gpt_config = {"model": judge_config.model}
                if judge_config.reasoning_effort:
                    gpt_config["reasoning_effort"] = judge_config.reasoning_effort

                judges["J01"] = GPTJudge(
                    config=gpt_config,
                    excluded_extractors=judge_config.excluded_extractors,
                    reduced_weight_extractors=judge_config.reduced_weight_extractors,
                )
            elif "gemini" in judge_key.lower():
                # Gemini judge config includes model and thinking_level
                gemini_config = {"model": judge_config.model}
                if judge_config.thinking_level:
                    gemini_config["thinking_level"] = judge_config.thinking_level

                judges["J02"] = GeminiJudge(
                    config=gemini_config,
                    excluded_extractors=judge_config.excluded_extractors,
                    reduced_weight_extractors=judge_config.reduced_weight_extractors,
                )

        return judges

    def _setup_rate_limiters(self) -> RateLimiterRegistry:
        """Setup rate limiters from config."""
        registry = RateLimiterRegistry()
        rate_limits = self.config.execution.rate_limits

        registry.register("openai", rpm=rate_limits.openai)
        registry.register("google", rpm=rate_limits.google)

        return registry

    def _get_reference_image_path(self, page_number: int) -> Optional[Path]:
        """Get path to reference image for a page."""
        if not self.reference_images_dir:
            return None

        # Try common naming patterns
        patterns = [
            f"page_{page_number:03d}.png",
            f"page_{page_number}.png",
            f"page{page_number:03d}.png",
            f"{page_number:03d}.png",
        ]

        for pattern in patterns:
            path = self.reference_images_dir / pattern
            if path.exists():
                return path

        return None

    async def _judge_page_async(
        self,
        judge: BaseJudge,
        page: PageExtraction,
        anon_id: str,
        extractor_id: str,
    ) -> Optional[PageJudgment]:
        """Judge a single page asynchronously with timeout."""
        # Check if judge can evaluate this extractor
        if not judge.can_judge(extractor_id):
            logger.debug(
                "Judge excluded for extractor",
                judge_id=judge.JUDGE_ID,
                extractor_id=extractor_id,
            )
            return None

        # Check if already judged (checkpoint)
        if self.checkpoint_manager:
            checkpoint_key = f"{judge.JUDGE_ID}_{anon_id}"
            if self.checkpoint_manager.is_page_judged(checkpoint_key, page.page_number):
                logger.debug(
                    "Page already judged",
                    judge_id=judge.JUDGE_ID,
                    anon_id=anon_id,
                    page=page.page_number,
                )
                return None

        # Rate limiting
        await self.rate_limiters.acquire(judge.PROVIDER)

        # Get reference image
        ref_image = self._get_reference_image_path(page.page_number)
        if ref_image is None:
            logger.warning(
                "No reference image found for page",
                page_number=page.page_number,
                anon_id=anon_id,
            )

        # Run judging in executor with timeout
        loop = asyncio.get_event_loop()
        timeout_seconds = self.config.execution.judging_timeout_seconds

        try:
            judgment = await asyncio.wait_for(
                loop.run_in_executor(
                    self.executor,
                    judge.judge_page,
                    page,
                    ref_image,
                    anon_id,
                ),
                timeout=timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.error(
                "Judging timed out",
                judge_id=judge.JUDGE_ID,
                page_number=page.page_number,
                anon_id=anon_id,
                timeout_seconds=timeout_seconds,
            )
            # Return a judgment with error instead of failing completely
            return PageJudgment(
                page_number=page.page_number,
                anon_id=anon_id,
                judge_id=judge.JUDGE_ID,
                overall_reasoning=f"Judging timed out after {timeout_seconds}s",
                model_used=judge.MODEL,
            )

        # Update checkpoint
        if self.checkpoint_manager and judgment:
            checkpoint_key = f"{judge.JUDGE_ID}_{anon_id}"
            self.checkpoint_manager.mark_page_judged(checkpoint_key, page.page_number)

        return judgment

    async def judge_extraction(
        self,
        anon_extraction: AnonymizedExtraction,
        extractor_id: str,
    ) -> dict[str, ExtractorJudgment]:
        """
        Judge all pages of an extraction with all applicable judges.

        Args:
            anon_extraction: Anonymized extraction to judge
            extractor_id: Real extractor ID (for cross-judge rules)

        Returns:
            Dict mapping judge_id to ExtractorJudgment
        """
        results: dict[str, ExtractorJudgment] = {}

        for judge_id, judge in self.judges.items():
            if not judge.can_judge(extractor_id):
                logger.info(
                    "Skipping judge for extractor",
                    judge_id=judge_id,
                    extractor_id=extractor_id,
                )
                continue

            logger.info(
                "Starting judging",
                judge_id=judge_id,
                anon_id=anon_extraction.anon_id,
                pages=len(anon_extraction.pages),
            )

            # Judge all pages
            page_judgments: list[PageJudgment] = []
            failed_pages: list[int] = []

            for page in anon_extraction.pages:
                judgment = await self._judge_page_async(
                    judge,
                    page,
                    anon_extraction.anon_id,
                    extractor_id,
                )

                if judgment:
                    page_judgments.append(judgment)
                    if not judgment.dimension_scores:
                        failed_pages.append(page.page_number)

            # Create extractor judgment
            results[judge_id] = ExtractorJudgment(
                extractor_id=extractor_id,
                anon_id=anon_extraction.anon_id,
                judge_id=judge_id,
                document_name=anon_extraction.document_name,
                page_judgments=page_judgments,
                failed_pages=failed_pages,
            )

            logger.info(
                "Judging completed",
                judge_id=judge_id,
                anon_id=anon_extraction.anon_id,
                successful=len(page_judgments) - len(failed_pages),
                failed=len(failed_pages),
            )

        return results

    async def judge_all(
        self,
        anonymized_extractions: dict[str, AnonymizedExtraction],
        extractor_mapping: dict[str, str],  # anon_id -> extractor_id
    ) -> dict[str, dict[str, ExtractorJudgment]]:
        """
        Judge all extractions with all judges.

        Args:
            anonymized_extractions: Dict mapping anon_id to extraction
            extractor_mapping: Dict mapping anon_id to real extractor_id

        Returns:
            Dict mapping anon_id to dict of judge_id to ExtractorJudgment
        """
        results: dict[str, dict[str, ExtractorJudgment]] = {}

        for anon_id, extraction in anonymized_extractions.items():
            extractor_id = extractor_mapping.get(anon_id, "unknown")

            logger.info(
                "Judging extraction",
                anon_id=anon_id,
                extractor_id=extractor_id,
            )

            judgments = await self.judge_extraction(extraction, extractor_id)
            results[anon_id] = judgments

        return results

    def judge_all_sync(
        self,
        anonymized_extractions: dict[str, AnonymizedExtraction],
        extractor_mapping: dict[str, str],
    ) -> dict[str, dict[str, ExtractorJudgment]]:
        """Synchronous wrapper for judge_all."""
        return asyncio.run(self.judge_all(anonymized_extractions, extractor_mapping))

    def get_judge_weight(self, judge_id: str, extractor_id: str) -> float:
        """Get the weight for a judge's evaluation of an extractor."""
        judge = self.judges.get(judge_id)
        if judge:
            return judge.get_weight(extractor_id)
        return 0.0

    def shutdown(self) -> None:
        """Shutdown the orchestrator."""
        self.executor.shutdown(wait=True)
