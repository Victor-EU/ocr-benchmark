#!/usr/bin/env python3
"""Run all extractors on the prepared dataset.

This script:
1. Loads configuration
2. Runs all enabled extractors
3. Saves extraction results
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from src.config.loader import load_config
from src.extractors.orchestrator import ExtractionOrchestrator
from src.utils.checkpoint import CheckpointManager

import structlog

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ]
)
logger = structlog.get_logger()


def run_extractions(
    config_path: Path,
    results_dir: Path,
    run_id: str,
    resume: bool = False,
) -> None:
    """
    Run all extractions.

    Args:
        config_path: Path to benchmark config
        results_dir: Results directory
        run_id: Unique run identifier
        resume: Whether to resume from checkpoint
    """
    logger.info("Loading configuration", config=str(config_path))
    config = load_config(config_path)

    # Setup directories
    run_dir = results_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    extractions_dir = run_dir / "extractions"
    extractions_dir.mkdir(exist_ok=True)

    # Save config snapshot
    config_snapshot = run_dir / "config.yaml"
    if not config_snapshot.exists():
        import shutil
        shutil.copy(config_path, config_snapshot)

    # Find PDF
    pdf_path = Path(config.document.source_pdf)
    if not pdf_path.is_absolute():
        # Try relative to config dir
        pdf_path = config_path.parent.parent / config.document.source_pdf
    if not pdf_path.exists():
        # Try in datasets dir
        dataset_dir = config_path.parent.parent / "datasets"
        for subdir in dataset_dir.iterdir():
            candidate = subdir / "full.pdf"
            if candidate.exists():
                pdf_path = candidate
                break

    if not pdf_path.exists():
        logger.error("PDF not found", path=str(pdf_path))
        sys.exit(1)

    logger.info("Using PDF", path=str(pdf_path))

    # Setup checkpoint manager
    checkpoint_manager = CheckpointManager(results_dir, run_id)
    if resume:
        checkpoint = checkpoint_manager.load()
        if checkpoint:
            logger.info("Resuming from checkpoint", phase=checkpoint.phase)
    else:
        checkpoint_manager.initialize("extraction")

    # Run extractions
    orchestrator = ExtractionOrchestrator(config, checkpoint_manager)

    try:
        logger.info("Starting extractions")
        results = orchestrator.run_all_sync(pdf_path, run_id)

        # Save results
        for extractor_id, extraction in results.items():
            ext_dir = extractions_dir / extractor_id
            ext_dir.mkdir(exist_ok=True)

            # Save full extraction
            extraction.save(ext_dir / "full_extraction.json")

            # Save full text
            if extraction.full_markdown:
                with open(ext_dir / "full_text.md", "w", encoding="utf-8") as f:
                    f.write(extraction.full_markdown)
            elif extraction.full_text:
                with open(ext_dir / "full_text.txt", "w", encoding="utf-8") as f:
                    f.write(extraction.full_text)

            # Save per-page results
            if extraction.pages:
                pages_dir = ext_dir / "pages"
                pages_dir.mkdir(exist_ok=True)
                for page in extraction.pages:
                    page_path = pages_dir / f"page_{page.page_number:03d}.json"
                    with open(page_path, "w", encoding="utf-8") as f:
                        json.dump(page.to_dict(), f, indent=2, ensure_ascii=False)

            logger.info(
                "Extraction saved",
                extractor=extractor_id,
                pages=extraction.total_pages,
                time_ms=extraction.processing_time_ms,
            )

        # Update checkpoint
        checkpoint_manager.advance_phase("extraction_complete")
        checkpoint_manager.force_save()

        logger.info("All extractions complete", count=len(results))

    finally:
        orchestrator.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Run OCR extractions")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent.parent / "configs" / "benchmark_config.yaml",
        help="Path to benchmark config",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).parent.parent / "results",
        help="Results directory",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Run ID (default: timestamp)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint",
    )

    args = parser.parse_args()

    # Generate run ID if not provided
    run_id = args.run_id or datetime.now().strftime("%Y-%m-%d_%H%M%S")

    run_extractions(
        args.config.resolve(),
        args.results_dir.resolve(),
        run_id,
        args.resume,
    )


if __name__ == "__main__":
    main()
