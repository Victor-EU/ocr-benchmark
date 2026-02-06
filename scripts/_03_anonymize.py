#!/usr/bin/env python3
"""Anonymize extraction results for blind evaluation.

This script:
1. Loads extraction results
2. Assigns anonymous IDs
3. Sanitizes content to remove identifying patterns
4. Saves anonymized versions with encrypted mapping
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from src.models.extraction import FullExtractionResult
from src.blinding.anonymizer import BlindingManager
from src.blinding.sanitizer import verify_anonymized_directory
from src.utils.pdf_utils import get_pdf_page_count

import structlog

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ]
)
logger = structlog.get_logger()


def anonymize_results(
    run_dir: Path,
    expected_pages: int | None = None,
) -> None:
    """
    Anonymize extraction results.

    Args:
        run_dir: Run directory containing extractions
        expected_pages: Expected number of pages (for alignment)
    """
    extractions_dir = run_dir / "extractions"
    anonymized_dir = run_dir / "anonymized"

    if not extractions_dir.exists():
        logger.error("Extractions directory not found", path=str(extractions_dir))
        sys.exit(1)

    # Load all extractions
    logger.info("Loading extractions")
    extractions: dict[str, FullExtractionResult] = {}

    for ext_dir in extractions_dir.iterdir():
        if ext_dir.is_dir():
            extraction_file = ext_dir / "full_extraction.json"
            if extraction_file.exists():
                extraction = FullExtractionResult.load(extraction_file)
                extractions[extraction.extractor_id] = extraction
                logger.info(
                    "Loaded extraction",
                    extractor=extraction.extractor_id,
                    pages=len(extraction.pages) if extraction.pages else 0,
                )

    if not extractions:
        logger.error("No extractions found")
        sys.exit(1)

    # Get expected pages from first extraction if not provided
    if expected_pages is None:
        first = next(iter(extractions.values()))
        expected_pages = first.total_pages or len(first.pages) if first.pages else 1

    # Load reference pages for alignment (if available)
    reference_pages = None
    datasets_dir = run_dir.parent.parent / "datasets"
    for dataset in datasets_dir.iterdir():
        reference_dir = dataset / "reference"
        if reference_dir.exists():
            reference_pages = []
            for i in range(1, expected_pages + 1):
                ref_file = reference_dir / f"page_{i:03d}.txt"
                if ref_file.exists():
                    with open(ref_file, "r", encoding="utf-8") as f:
                        reference_pages.append(f.read())
            if reference_pages:
                logger.info("Loaded reference pages", count=len(reference_pages))
            break

    # Create blinding manager
    blinding_manager = BlindingManager(
        output_dir=anonymized_dir,
        reference_pages=reference_pages,
    )

    # Get run ID from directory name
    run_id = run_dir.name

    # Anonymize all extractions
    logger.info("Anonymizing extractions", count=len(extractions))
    anonymized = blinding_manager.anonymize_all(
        extractions,
        run_id,
        expected_pages,
    )

    logger.info("Anonymization complete", count=len(anonymized))

    # Verify anonymization
    logger.info("Verifying anonymization")
    issues = verify_anonymized_directory(anonymized_dir)

    if issues:
        logger.warning("Anonymization issues found", count=len(issues))
        for file_path, patterns in issues.items():
            logger.warning("Identifying patterns found", file=file_path, patterns=patterns)
    else:
        logger.info("Anonymization verified - no identifying patterns found")


def main():
    parser = argparse.ArgumentParser(description="Anonymize extraction results")
    parser.add_argument(
        "--run-id",
        type=str,
        required=True,
        help="Run ID to anonymize",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).parent.parent / "results",
        help="Results directory",
    )
    parser.add_argument(
        "--expected-pages",
        type=int,
        default=None,
        help="Expected number of pages",
    )

    args = parser.parse_args()

    run_dir = args.results_dir / args.run_id

    if not run_dir.exists():
        logger.error("Run directory not found", path=str(run_dir))
        sys.exit(1)

    anonymize_results(run_dir, args.expected_pages)


if __name__ == "__main__":
    main()
