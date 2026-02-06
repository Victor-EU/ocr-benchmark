#!/usr/bin/env python3
"""
Run Multi-Objective Benchmark

Evaluates extractors using three independent, rule-based metrics:
1. Text Content - Raw information capture
2. Table Extraction - Table structure and data accuracy
3. Structure - Layout and formatting preservation

Usage:
    python run_multi_objective_benchmark.py
    python run_multi_objective_benchmark.py --pages 1-50  # Quick test
    python run_multi_objective_benchmark.py --extractor E03  # Single extractor
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional, List
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.comparison import (
    MultiObjectiveBenchmark,
    ExtractorBenchmarkResult,
    BenchmarkComparison,
)

import structlog

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ]
)
logger = structlog.get_logger()


# Extractor configurations (E06 Landing AI is reference)
EXTRACTORS = {
    # Traditional extractors (no AI)
    "E01": {"name": "PyMuPDF", "dir": "E01"},  # Native PDF text extraction
    "E02": {"name": "Tesseract", "dir": "tesseract_20260202"},  # Traditional OCR
    # AI-powered extractors
    "E03": {"name": "Docling", "dir": "E03"},
    "E06": {"name": "Landing AI", "dir": "E06"},
    "E07": {"name": "GPT-5.2", "dir": "gpt52_20260202"},
    "E08": {"name": "Gemini 2.5 Flash", "dir": "E08_20260202"},
    "E09": {"name": "Gemini 3 Pro Preview", "dir": "E09_20260202"},
    "E10": {"name": "LlamaParse", "dir": "llamaparse_v2_20260204_172546"},
    "E11": {"name": "Gemini 3 Flash Preview", "dir": "E11_20260202"},
    "E12": {"name": "ABBYY", "dir": "abbyy_20260205"},
}

# Reference extractor
REFERENCE_EXTRACTOR = "E06"


def load_pages_from_dir(
    pages_dir: Path,
    page_range: Optional[tuple] = None,
) -> Dict[int, str]:
    """
    Load page content from directory of JSON files.

    Args:
        pages_dir: Directory containing page_XXX.json files
        page_range: Optional (start, end) to limit pages

    Returns:
        Dict of page_number -> text content
    """
    pages = {}

    for page_file in sorted(pages_dir.glob("page_*.json")):
        try:
            # Extract page number from filename
            page_num_str = page_file.stem.split("_")[-1]
            page_num = int(page_num_str)

            # Apply range filter
            if page_range:
                if page_num < page_range[0] or page_num > page_range[1]:
                    continue

            with open(page_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Get content - prefer markdown, fall back to text
            content = data.get('markdown') or data.get('text') or ""

            if page_num > 0 and content:
                pages[page_num] = content

        except Exception as e:
            logger.warning("Failed to load page", file=str(page_file), error=str(e))
            continue

    return pages


def find_extraction_dir(base_dir: Path, extractor_id: str) -> Optional[Path]:
    """Find the extraction directory for an extractor."""
    ext_config = EXTRACTORS.get(extractor_id, {})
    dir_name = ext_config.get("dir", extractor_id)

    # Try direct directory match (new extractions like E08_20260202, gpt52_20260202)
    direct_dir = base_dir / dir_name
    if direct_dir.exists():
        return direct_dir

    # Try comparison run
    comparison_dir = base_dir / "comparison_20260130" / "extractions" / extractor_id
    if comparison_dir.exists():
        return comparison_dir

    # Try nested extractions structure
    for run_dir in base_dir.iterdir():
        if run_dir.is_dir():
            ext_dir = run_dir / "extractions" / extractor_id
            if ext_dir.exists():
                return ext_dir

    return None


def run_benchmark(
    results_dir: Path,
    output_dir: Path,
    document_profile_path: Optional[Path] = None,
    page_range: Optional[tuple] = None,
    extractors_to_test: Optional[List[str]] = None,
) -> BenchmarkComparison:
    """
    Run the multi-objective benchmark.

    Args:
        results_dir: Directory containing extraction results
        output_dir: Where to save benchmark results
        document_profile_path: Path to document analysis profile
        page_range: Optional (start, end) page range
        extractors_to_test: Optional list of extractor IDs to test

    Returns:
        BenchmarkComparison with all results
    """
    logger.info("Starting Multi-Objective Benchmark")

    # Initialize benchmark
    benchmark = MultiObjectiveBenchmark(
        document_profile_path=document_profile_path,
        use_complexity_weights=document_profile_path is not None,
    )

    # Load reference pages
    ref_dir = find_extraction_dir(results_dir, REFERENCE_EXTRACTOR)
    if not ref_dir:
        raise FileNotFoundError(f"Reference extractor {REFERENCE_EXTRACTOR} not found")

    ref_pages_dir = ref_dir / "pages"
    if not ref_pages_dir.exists():
        raise FileNotFoundError(f"Reference pages not found: {ref_pages_dir}")

    logger.info("Loading reference pages", extractor=REFERENCE_EXTRACTOR, dir=str(ref_pages_dir))
    reference_pages = load_pages_from_dir(ref_pages_dir, page_range)
    logger.info("Loaded reference pages", count=len(reference_pages))

    if not reference_pages:
        raise ValueError("No reference pages loaded")

    # Determine which extractors to test
    test_extractors = extractors_to_test or list(EXTRACTORS.keys())
    test_extractors = [e for e in test_extractors if e != REFERENCE_EXTRACTOR]

    # Load candidate extractions
    candidate_extractions = {}
    extractor_names = {}

    for ext_id in test_extractors:
        if ext_id not in EXTRACTORS:
            logger.warning("Unknown extractor", extractor=ext_id)
            continue

        ext_config = EXTRACTORS[ext_id]
        ext_dir = find_extraction_dir(results_dir, ext_id)

        if not ext_dir:
            logger.warning("Extractor not found", extractor=ext_id)
            continue

        pages_dir = ext_dir / "pages"
        if not pages_dir.exists():
            logger.warning("Pages directory not found", extractor=ext_id, dir=str(pages_dir))
            continue

        logger.info("Loading extractor pages", extractor=ext_id, dir=str(pages_dir))
        pages = load_pages_from_dir(pages_dir, page_range)

        if pages:
            candidate_extractions[ext_id] = pages
            extractor_names[ext_id] = ext_config["name"]
            logger.info("Loaded pages", extractor=ext_id, count=len(pages))

    if not candidate_extractions:
        raise ValueError("No candidate extractions loaded")

    # Run comparison
    logger.info("Running benchmark comparison", extractors=list(candidate_extractions.keys()))

    comparison = benchmark.compare_extractors(
        reference_pages=reference_pages,
        candidate_extractions=candidate_extractions,
        extractor_names=extractor_names,
        document_name="Lufthansa Annual Report 2024",
        reference_extractor=REFERENCE_EXTRACTOR,
    )

    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save JSON
    json_path = output_dir / "multi_objective_results.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(comparison.to_dict(), f, indent=2)
    logger.info("Saved JSON results", path=str(json_path))

    # Generate and save report
    report_path = output_dir / "multi_objective_report.md"
    benchmark.generate_report(comparison, report_path)
    logger.info("Saved report", path=str(report_path))

    # Print summary
    print("\n" + "=" * 70)
    print(comparison.summary_table())
    print("=" * 70)

    return comparison


def main():
    parser = argparse.ArgumentParser(
        description="Run Multi-Objective OCR Benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full benchmark
  python run_multi_objective_benchmark.py

  # Quick test on first 50 pages
  python run_multi_objective_benchmark.py --pages 1-50

  # Test single extractor
  python run_multi_objective_benchmark.py --extractor E03
        """,
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).parent.parent / "results",
        help="Directory containing extraction results",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent.parent / "analysis" / "benchmark",
        help="Output directory for benchmark results",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=Path(__file__).parent.parent / "analysis" / "document_profile.json",
        help="Path to document profile for complexity weighting",
    )
    parser.add_argument(
        "--pages",
        type=str,
        default=None,
        help="Page range to evaluate (e.g., '1-50')",
    )
    parser.add_argument(
        "--extractor",
        type=str,
        action='append',
        dest='extractors',
        help="Specific extractor(s) to test (can be used multiple times)",
    )
    parser.add_argument(
        "--no-weights",
        action="store_true",
        help="Disable complexity weighting",
    )

    args = parser.parse_args()

    # Parse page range
    page_range = None
    if args.pages:
        try:
            parts = args.pages.split('-')
            page_range = (int(parts[0]), int(parts[1]))
        except (ValueError, IndexError):
            logger.error("Invalid page range format", value=args.pages)
            sys.exit(1)

    # Check profile exists
    profile_path = args.profile if args.profile.exists() else None
    if args.no_weights:
        profile_path = None

    if not profile_path:
        logger.warning("Running without complexity weighting")

    try:
        run_benchmark(
            results_dir=args.results_dir.resolve(),
            output_dir=args.output_dir.resolve(),
            document_profile_path=profile_path,
            page_range=page_range,
            extractors_to_test=args.extractors,
        )
    except Exception as e:
        logger.error("Benchmark failed", error=str(e))
        raise


if __name__ == "__main__":
    main()
