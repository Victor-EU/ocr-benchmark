#!/usr/bin/env python3
"""Run the complete OCR benchmark pipeline.

This script orchestrates all pipeline steps:
1. Prepare dataset
2. Run extractions
3. Anonymize results
4. Run judging
5. Reveal and score
6. Generate report
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

import structlog

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ]
)
logger = structlog.get_logger()


def run_pipeline(
    pdf_path: Path,
    config_path: Path,
    results_dir: Path,
    run_id: Optional[str] = None,
    resume: bool = False,
    resume_run_id: Optional[str] = None,
    sample_pages: Optional[List[int]] = None,
    skip_steps: Optional[List[str]] = None,
) -> None:
    """
    Run the complete benchmark pipeline.

    Args:
        pdf_path: Path to source PDF
        config_path: Path to benchmark config
        results_dir: Results directory
        run_id: Optional run ID (default: timestamp)
        resume: Whether to resume a previous run
        resume_run_id: ID of run to resume
        sample_pages: Pages for sample comparisons in report
        skip_steps: Steps to skip (e.g., ["prepare", "extract"])
    """
    skip_steps = skip_steps or []

    # Generate or use run ID
    if resume and resume_run_id:
        run_id = resume_run_id
        logger.info("Resuming run", run_id=run_id)
    elif not run_id:
        run_id = datetime.now().strftime("%Y-%m-%d_%H%M%S")

    logger.info("Starting pipeline", run_id=run_id, pdf=str(pdf_path))

    # Import step functions
    from scripts import (
        prepare_dataset,
        run_extractions,
        anonymize_results,
        run_judging,
        reveal_and_score,
        generate_report,
    )

    base_dir = Path(__file__).parent.parent

    # Step 1: Prepare dataset
    if "prepare" not in skip_steps and not resume:
        logger.info("="*60)
        logger.info("STEP 1: Prepare dataset")
        logger.info("="*60)

        # Determine dataset output directory
        dataset_dir = base_dir / "datasets" / pdf_path.stem.replace(" ", "_").lower()

        if not dataset_dir.exists():
            prepare_dataset(pdf_path, dataset_dir, dpi=300)
        else:
            logger.info("Dataset already exists, skipping preparation")

    # Step 2: Run extractions
    if "extract" not in skip_steps:
        logger.info("="*60)
        logger.info("STEP 2: Run extractions")
        logger.info("="*60)

        run_extractions(config_path, results_dir, run_id, resume)

    # Step 3: Anonymize
    if "anonymize" not in skip_steps:
        logger.info("="*60)
        logger.info("STEP 3: Anonymize results")
        logger.info("="*60)

        run_dir = results_dir / run_id
        anonymize_results(run_dir)

    # Step 4: Run judging
    if "judge" not in skip_steps:
        logger.info("="*60)
        logger.info("STEP 4: Run judging")
        logger.info("="*60)

        run_dir = results_dir / run_id
        run_judging(run_dir, config_path, resume)

    # Step 5: Reveal and score
    if "score" not in skip_steps:
        logger.info("="*60)
        logger.info("STEP 5: Reveal and score")
        logger.info("="*60)

        run_dir = results_dir / run_id
        reveal_and_score(run_dir, config_path)

    # Step 6: Generate report
    if "report" not in skip_steps:
        logger.info("="*60)
        logger.info("STEP 6: Generate report")
        logger.info("="*60)

        run_dir = results_dir / run_id
        generate_report(run_dir, sample_pages or [1, 50, 100, 200, 300, 400])

    logger.info("="*60)
    logger.info("PIPELINE COMPLETE")
    logger.info("="*60)
    logger.info("Run ID: %s", run_id)
    logger.info("Results: %s", str(results_dir / run_id))
    logger.info("Report: %s", str(results_dir / run_id / "report" / "report.html"))


def main():
    parser = argparse.ArgumentParser(
        description="Run complete OCR benchmark pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline
  python run_full_pipeline.py --pdf "document.pdf"

  # Resume a failed run
  python run_full_pipeline.py --resume --run-id 2024-01-30_001

  # Skip extraction (already done)
  python run_full_pipeline.py --pdf "document.pdf" --skip extract

  # Only generate report
  python run_full_pipeline.py --run-id 2024-01-30_001 --skip prepare,extract,anonymize,judge,score
        """,
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help="Path to source PDF",
    )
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
        help="Resume a previous run",
    )
    parser.add_argument(
        "--skip",
        type=str,
        default=None,
        help="Steps to skip (comma-separated: prepare,extract,anonymize,judge,score,report)",
    )
    parser.add_argument(
        "--sample-pages",
        type=str,
        default="1,10,50",
        help="Pages for sample comparisons (comma-separated)",
    )

    args = parser.parse_args()

    # Validate arguments
    if not args.resume and not args.pdf:
        # Check if PDF is in config
        if not args.config.exists():
            parser.error("--pdf is required unless resuming a run")

    # Get PDF path
    pdf_path = args.pdf
    if pdf_path:
        pdf_path = pdf_path.resolve()
        if not pdf_path.exists():
            logger.error("PDF not found", path=str(pdf_path))
            sys.exit(1)

    # Parse skip steps
    skip_steps = None
    if args.skip:
        skip_steps = [s.strip() for s in args.skip.split(",")]

    # Parse sample pages
    sample_pages = [int(p.strip()) for p in args.sample_pages.split(",")]

    run_pipeline(
        pdf_path=pdf_path,
        config_path=args.config.resolve(),
        results_dir=args.results_dir.resolve(),
        run_id=args.run_id,
        resume=args.resume,
        resume_run_id=args.run_id if args.resume else None,
        sample_pages=sample_pages,
        skip_steps=skip_steps,
    )


if __name__ == "__main__":
    main()
