"""Orchestrator for concurrent extraction execution."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import structlog

from ..config.loader import BenchmarkConfig
from ..models.extraction import FullExtractionResult
from ..models.checkpoint import CheckpointState
from ..utils.rate_limiter import RateLimiterRegistry, create_default_registry
from ..utils.checkpoint import CheckpointManager
from ..errors import ExtractionError, TimeoutError as ExtractionTimeoutError
from .base import BaseExtractor
from .registry import ExtractorRegistry

logger = structlog.get_logger()


class ExtractionTimeout(Exception):
    """Raised when extraction times out."""
    pass


class ExtractionOrchestrator:
    """Orchestrate extraction with optimal concurrency."""

    def __init__(
        self,
        config: BenchmarkConfig,
        checkpoint_manager: Optional[CheckpointManager] = None,
    ):
        """
        Initialize orchestrator.

        Args:
            config: Benchmark configuration
            checkpoint_manager: Optional checkpoint manager for resume support
        """
        self.config = config
        self.checkpoint_manager = checkpoint_manager

        # Thread pool for local CPU-bound extractors
        self.local_executor = ThreadPoolExecutor(
            max_workers=config.execution.local_extractors_parallel
        )

        # Semaphore for GPU extractors (only one at a time)
        self.gpu_semaphore = asyncio.Semaphore(1)

        # Rate limiters for API extractors
        self.rate_limiters = self._setup_rate_limiters()

        # Results storage
        self.results: dict[str, FullExtractionResult] = {}

    def _setup_rate_limiters(self) -> RateLimiterRegistry:
        """Setup rate limiters from config."""
        registry = RateLimiterRegistry()
        rate_limits = self.config.execution.rate_limits

        registry.register("openai", rpm=rate_limits.openai)
        registry.register("google", rpm=rate_limits.google)
        registry.register("llama_cloud", rpm=rate_limits.llama_cloud)
        registry.register("landing_ai", rpm=rate_limits.landing_ai)

        return registry

    def _create_extractor(self, extractor_key: str) -> BaseExtractor:
        """Create an extractor instance from config key."""
        extractor_config = self.config.extractors.get(extractor_key)
        if not extractor_config:
            raise ValueError(f"Unknown extractor config: {extractor_key}")

        # Extract ID from key (e.g., "E01_pymupdf" -> "E01")
        extractor_id = self.config.get_extractor_id(extractor_key)

        return ExtractorRegistry.create(
            extractor_id,
            extractor_config.config if extractor_config else None,
        )

    async def _run_local_extractor(
        self,
        extractor: BaseExtractor,
        pdf_path: Path,
        run_id: str,
    ) -> FullExtractionResult:
        """Run a local CPU-bound extractor in thread pool with timeout."""
        loop = asyncio.get_event_loop()
        timeout_seconds = self.config.execution.extraction_timeout_seconds

        logger.info(
            "Starting local extraction",
            extractor_id=extractor.EXTRACTOR_ID,
            extractor_name=extractor.EXTRACTOR_NAME,
            timeout_seconds=timeout_seconds,
        )

        try:
            result = await asyncio.wait_for(
                loop.run_in_executor(
                    self.local_executor,
                    extractor.extract,
                    pdf_path,
                    run_id,
                ),
                timeout=timeout_seconds,
            )
            logger.info(
                "Local extraction completed",
                extractor_id=extractor.EXTRACTOR_ID,
                pages=result.total_pages,
                time_ms=result.processing_time_ms,
            )
            return result
        except asyncio.TimeoutError:
            logger.error(
                "Local extraction timed out",
                extractor_id=extractor.EXTRACTOR_ID,
                timeout_seconds=timeout_seconds,
            )
            raise ExtractionTimeout(
                f"Extraction with {extractor.EXTRACTOR_ID} timed out after {timeout_seconds}s"
            )
        except Exception as e:
            logger.error(
                "Local extraction failed",
                extractor_id=extractor.EXTRACTOR_ID,
                error=str(e),
            )
            raise

    async def _run_gpu_extractor(
        self,
        extractor: BaseExtractor,
        pdf_path: Path,
        run_id: str,
    ) -> FullExtractionResult:
        """Run a GPU extractor with semaphore to prevent memory conflicts and timeout."""
        async with self.gpu_semaphore:
            loop = asyncio.get_event_loop()
            timeout_seconds = self.config.execution.extraction_timeout_seconds

            logger.info(
                "Starting GPU extraction",
                extractor_id=extractor.EXTRACTOR_ID,
                timeout_seconds=timeout_seconds,
            )

            try:
                result = await asyncio.wait_for(
                    loop.run_in_executor(
                        None,  # Use default executor
                        extractor.extract,
                        pdf_path,
                        run_id,
                    ),
                    timeout=timeout_seconds,
                )
                logger.info(
                    "GPU extraction completed",
                    extractor_id=extractor.EXTRACTOR_ID,
                    pages=result.total_pages,
                    time_ms=result.processing_time_ms,
                )
                return result
            except asyncio.TimeoutError:
                logger.error(
                    "GPU extraction timed out",
                    extractor_id=extractor.EXTRACTOR_ID,
                    timeout_seconds=timeout_seconds,
                )
                raise ExtractionTimeout(
                    f"Extraction with {extractor.EXTRACTOR_ID} timed out after {timeout_seconds}s"
                )
            except Exception as e:
                logger.error(
                    "GPU extraction failed",
                    extractor_id=extractor.EXTRACTOR_ID,
                    error=str(e),
                )
                raise

    async def _run_api_extractor(
        self,
        extractor: BaseExtractor,
        pdf_path: Path,
        run_id: str,
    ) -> FullExtractionResult:
        """Run an API-based extractor with rate limiting and timeout."""
        if extractor.PROVIDER:
            await self.rate_limiters.acquire(extractor.PROVIDER)

        timeout_seconds = self.config.execution.extraction_timeout_seconds

        logger.info(
            "Starting API extraction",
            extractor_id=extractor.EXTRACTOR_ID,
            provider=extractor.PROVIDER,
            timeout_seconds=timeout_seconds,
        )

        loop = asyncio.get_event_loop()

        try:
            result = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    extractor.extract,
                    pdf_path,
                    run_id,
                ),
                timeout=timeout_seconds,
            )
            logger.info(
                "API extraction completed",
                extractor_id=extractor.EXTRACTOR_ID,
                pages=result.total_pages,
                time_ms=result.processing_time_ms,
                cost_usd=result.estimated_cost_usd,
            )
            return result
        except asyncio.TimeoutError:
            logger.error(
                "API extraction timed out",
                extractor_id=extractor.EXTRACTOR_ID,
                timeout_seconds=timeout_seconds,
            )
            raise ExtractionTimeout(
                f"Extraction with {extractor.EXTRACTOR_ID} timed out after {timeout_seconds}s"
            )
        except Exception as e:
            logger.error(
                "API extraction failed",
                extractor_id=extractor.EXTRACTOR_ID,
                error=str(e),
            )
            raise

    async def _run_extractor_with_checkpoint(
        self,
        extractor_key: str,
        extractor: BaseExtractor,
        pdf_path: Path,
        run_id: str,
    ) -> Optional[FullExtractionResult]:
        """Run extractor with checkpoint support."""
        extractor_id = extractor.EXTRACTOR_ID

        # Check if already completed
        if self.checkpoint_manager and self.checkpoint_manager.is_extractor_completed(extractor_id):
            logger.info("Skipping completed extractor", extractor_id=extractor_id)
            return None

        # Mark as started
        if self.checkpoint_manager:
            self.checkpoint_manager.mark_extractor_started(extractor_id)

        try:
            # Choose execution method based on extractor type
            if extractor.requires_gpu:
                result = await self._run_gpu_extractor(extractor, pdf_path, run_id)
            elif extractor.is_api_based:
                result = await self._run_api_extractor(extractor, pdf_path, run_id)
            else:
                result = await self._run_local_extractor(extractor, pdf_path, run_id)

            # Mark as completed
            if self.checkpoint_manager:
                self.checkpoint_manager.mark_extractor_completed(extractor_id)

            return result

        except Exception as e:
            if self.checkpoint_manager:
                self.checkpoint_manager.record_error(f"{extractor_id}: {str(e)}")
            raise

    async def run_all(self, pdf_path: Path, run_id: str) -> dict[str, FullExtractionResult]:
        """
        Run all enabled extractors with optimal parallelism.

        Args:
            pdf_path: Path to PDF file
            run_id: Unique run identifier

        Returns:
            Dict mapping extractor ID to extraction result
        """
        enabled_extractors = self.config.get_enabled_extractors()

        # Group extractors by type
        local_tasks = []
        gpu_tasks = []
        api_tasks = []

        for extractor_key, extractor_config in enabled_extractors.items():
            extractor = self._create_extractor(extractor_key)

            task = self._run_extractor_with_checkpoint(
                extractor_key,
                extractor,
                pdf_path,
                run_id,
            )

            if extractor.requires_gpu:
                gpu_tasks.append((extractor.EXTRACTOR_ID, task))
            elif extractor.is_api_based:
                api_tasks.append((extractor.EXTRACTOR_ID, task))
            else:
                local_tasks.append((extractor.EXTRACTOR_ID, task))

        # Run all groups concurrently
        all_tasks = local_tasks + gpu_tasks + api_tasks

        logger.info(
            "Starting all extractions",
            local=len(local_tasks),
            gpu=len(gpu_tasks),
            api=len(api_tasks),
        )

        # Gather all results
        task_results = await asyncio.gather(
            *[task for _, task in all_tasks],
            return_exceptions=True,
        )

        # Process results
        results: dict[str, FullExtractionResult] = {}
        errors: list[tuple[str, Exception]] = []

        for (extractor_id, _), result in zip(all_tasks, task_results):
            if isinstance(result, Exception):
                errors.append((extractor_id, result))
                logger.error(
                    "Extractor failed",
                    extractor_id=extractor_id,
                    error=str(result),
                )
            elif result is not None:
                results[extractor_id] = result

        if errors:
            logger.warning(
                "Some extractors failed",
                failed_count=len(errors),
                successful_count=len(results),
            )

        self.results = results
        return results

    def run_all_sync(self, pdf_path: Path, run_id: str) -> dict[str, FullExtractionResult]:
        """Synchronous wrapper for run_all."""
        return asyncio.run(self.run_all(pdf_path, run_id))

    def shutdown(self) -> None:
        """Shutdown the orchestrator and release resources."""
        self.local_executor.shutdown(wait=True)
