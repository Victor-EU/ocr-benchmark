#!/usr/bin/env python3
"""Generate HTML report from benchmark results.

This script:
1. Loads final scores
2. Optionally loads extractions for sample comparisons
3. Generates HTML dashboard report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.scores import BenchmarkResults
from src.models.extraction import FullExtractionResult
from src.reporting.generator import ReportGenerator

import structlog

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ]
)
logger = structlog.get_logger()


def generate_report(
    run_dir: Path,
    sample_pages: list[int] | None = None,
) -> None:
    """
    Generate HTML report.

    Args:
        run_dir: Run directory
        sample_pages: Pages to include in sample comparisons
    """
    scores_dir = run_dir / "scores"
    extractions_dir = run_dir / "extractions"
    report_dir = run_dir / "report"

    # Load results
    raw_scores_path = scores_dir / "raw_scores.json"
    if not raw_scores_path.exists():
        logger.error("Scores not found - run 05_reveal_and_score.py first")
        sys.exit(1)

    with open(raw_scores_path, "r", encoding="utf-8") as f:
        results_data = json.load(f)
    results = BenchmarkResults.from_dict(results_data)

    logger.info("Loaded results", extractors=len(results.rankings))

    # Load extractions for comparisons
    extractions: dict[str, FullExtractionResult] = {}
    if sample_pages and extractions_dir.exists():
        for ext_dir in extractions_dir.iterdir():
            if ext_dir.is_dir():
                extraction_file = ext_dir / "full_extraction.json"
                if extraction_file.exists():
                    extraction = FullExtractionResult.load(extraction_file)
                    extractions[extraction.extractor_id] = extraction

        logger.info("Loaded extractions for comparisons", count=len(extractions))

    # Generate report
    generator = ReportGenerator(report_dir)
    report_path = generator.generate(
        results,
        extractions if sample_pages else None,
        sample_pages,
    )

    logger.info("Report generated", path=str(report_path))
    print(f"\nReport generated: {report_path}")
    print(f"Open in browser: file://{report_path.absolute()}")


def main():
    parser = argparse.ArgumentParser(description="Generate benchmark report")
    parser.add_argument(
        "--run-id",
        type=str,
        required=True,
        help="Run ID to report",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).parent.parent / "results",
        help="Results directory",
    )
    parser.add_argument(
        "--sample-pages",
        type=str,
        default=None,
        help="Pages for sample comparisons (comma-separated, e.g., '1,10,50')",
    )

    args = parser.parse_args()

    run_dir = args.results_dir / args.run_id

    if not run_dir.exists():
        logger.error("Run directory not found", path=str(run_dir))
        sys.exit(1)

    # Parse sample pages
    sample_pages = None
    if args.sample_pages:
        sample_pages = [int(p.strip()) for p in args.sample_pages.split(",")]

    generate_report(run_dir, sample_pages)


if __name__ == "__main__":
    main()
