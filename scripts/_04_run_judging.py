#!/usr/bin/env python3
"""Run LLM judges on anonymized extractions.

This script:
1. Loads anonymized extractions
2. Runs all enabled judges with cross-judge rules
3. Saves judgments per page
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from src.config.loader import load_config
from src.models.extraction import PageExtraction
from src.blinding.anonymizer import AnonymizedExtraction, Revealer
from src.judges.orchestrator import JudgingOrchestrator
from src.utils.checkpoint import CheckpointManager

import structlog

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ]
)
logger = structlog.get_logger()


def load_anonymized_extractions(anonymized_dir: Path) -> dict[str, AnonymizedExtraction]:
    """Load anonymized extractions from disk."""
    extractions: dict[str, AnonymizedExtraction] = {}

    for anon_dir in anonymized_dir.iterdir():
        if anon_dir.is_dir() and anon_dir.name.startswith("anon_"):
            anon_id = anon_dir.name

            # Load pages
            pages_dir = anon_dir / "pages"
            pages: list[PageExtraction] = []

            if pages_dir.exists():
                for page_file in sorted(pages_dir.glob("page_*.json")):
                    with open(page_file, "r", encoding="utf-8") as f:
                        page_data = json.load(f)
                    pages.append(PageExtraction.from_dict(page_data))

            # Get document name from full text
            full_text_path = anon_dir / "full_text.md"
            document_name = "unknown"

            extractions[anon_id] = AnonymizedExtraction(
                anon_id=anon_id,
                document_name=document_name,
                pages=pages,
                page_alignment_method="loaded",
                page_alignment_confidence=1.0,
            )

            logger.info("Loaded anonymized extraction", anon_id=anon_id, pages=len(pages))

    return extractions


def run_judging(
    run_dir: Path,
    config_path: Path,
    resume: bool = False,
) -> None:
    """
    Run judging on anonymized extractions.

    Args:
        run_dir: Run directory
        config_path: Path to benchmark config
        resume: Whether to resume from checkpoint
    """
    anonymized_dir = run_dir / "anonymized"
    judgments_dir = run_dir / "judgments"

    if not anonymized_dir.exists():
        logger.error("Anonymized directory not found", path=str(anonymized_dir))
        sys.exit(1)

    # Load config
    config = load_config(config_path)

    # Load anonymized extractions
    logger.info("Loading anonymized extractions")
    anonymized = load_anonymized_extractions(anonymized_dir)

    if not anonymized:
        logger.error("No anonymized extractions found")
        sys.exit(1)

    # Load mapping (need extractor IDs for cross-judge rules)
    mapping_path = anonymized_dir / "mapping.json.enc"
    if not mapping_path.exists():
        mapping_path = anonymized_dir / "mapping.json"

    revealer = Revealer(mapping_path)
    extractor_mapping = revealer.reveal_all()

    logger.info("Loaded mapping", count=len(extractor_mapping))

    # Validate page counts across all extractions
    page_counts: dict[str, int] = {}
    for anon_id, extraction in anonymized.items():
        page_counts[anon_id] = len(extraction.pages)

    unique_counts = set(page_counts.values())
    if len(unique_counts) > 1:
        logger.warning(
            "Page count mismatch detected across extractions",
            counts=page_counts,
            unique_counts=list(unique_counts),
        )
        # Find the most common page count (mode)
        from collections import Counter
        count_freq = Counter(page_counts.values())
        expected_pages = count_freq.most_common(1)[0][0]
        logger.warning(
            "Using most common page count as reference",
            expected_pages=expected_pages,
        )

        # Log extractions that differ
        for anon_id, count in page_counts.items():
            if count != expected_pages:
                extractor_id = extractor_mapping.get(anon_id, "unknown")
                logger.warning(
                    "Extractor has different page count",
                    anon_id=anon_id,
                    extractor_id=extractor_id,
                    page_count=count,
                    expected=expected_pages,
                )
    else:
        expected_pages = list(unique_counts)[0] if unique_counts else 0
        logger.info("Page count validation passed", pages=expected_pages)

    # Setup checkpoint
    checkpoint_manager = CheckpointManager(run_dir.parent, run_dir.name)
    if resume:
        checkpoint = checkpoint_manager.load()
        if checkpoint:
            logger.info("Resuming from checkpoint", phase=checkpoint.phase)
    else:
        checkpoint_manager.load_or_initialize("judging")

    # Find reference images - match based on document name from extractions
    reference_images_dir = None
    datasets_dir = run_dir.parent.parent / "datasets"

    # Get document name from anonymized extractions
    document_name = None
    for anon_id, extraction in anonymized.items():
        if extraction.document_name and extraction.document_name != "unknown":
            document_name = extraction.document_name
            break

    # Also try to get from config in run directory
    config_path = run_dir / "config.yaml"
    if config_path.exists() and not document_name:
        with open(config_path, "r") as f:
            run_config = yaml.safe_load(f)
        if run_config and "document" in run_config:
            document_name = run_config["document"].get("source_pdf", "")

    # Search for matching dataset
    if datasets_dir.exists():
        for dataset in datasets_dir.iterdir():
            if not dataset.is_dir():
                continue

            pages_dir = dataset / "pages"
            if not pages_dir.exists():
                continue

            # Try to match by dataset name similarity to document name
            if document_name:
                # Normalize names for comparison
                dataset_name = dataset.name.lower().replace("_", " ").replace("-", " ")
                doc_stem = Path(document_name).stem.lower().replace("_", " ").replace("-", " ")

                # Check for partial match
                if doc_stem in dataset_name or dataset_name in doc_stem:
                    reference_images_dir = pages_dir
                    logger.info("Matched dataset to document", dataset=dataset.name, document=document_name)
                    break

            # Also check metadata.json for source_path match
            metadata_path = dataset / "metadata.json"
            if metadata_path.exists():
                with open(metadata_path, "r") as f:
                    metadata = json.load(f)
                source_path = metadata.get("source_path", "")
                if document_name and Path(document_name).name in source_path:
                    reference_images_dir = pages_dir
                    logger.info("Matched dataset via metadata", dataset=dataset.name)
                    break

        # Fallback: use first dataset if no match found
        if not reference_images_dir:
            for dataset in datasets_dir.iterdir():
                pages_dir = dataset / "pages"
                if pages_dir.exists():
                    reference_images_dir = pages_dir
                    logger.warning("No dataset match found, using first available", dataset=dataset.name)
                    break

    if reference_images_dir:
        logger.info("Reference images directory", path=str(reference_images_dir))

    # Create judging orchestrator
    orchestrator = JudgingOrchestrator(
        config=config,
        reference_images_dir=reference_images_dir,
        checkpoint_manager=checkpoint_manager,
    )

    try:
        logger.info("Starting judging", extractors=len(anonymized))

        # Run all judges
        all_judgments = orchestrator.judge_all_sync(anonymized, extractor_mapping)

        # Save judgments
        judgments_dir.mkdir(exist_ok=True)

        for anon_id, judge_judgments in all_judgments.items():
            for judge_id, ext_judgment in judge_judgments.items():
                judge_dir = judgments_dir / judge_id / anon_id
                judge_dir.mkdir(parents=True, exist_ok=True)

                # Save each page judgment
                for page_judgment in ext_judgment.page_judgments:
                    page_path = judge_dir / f"page_{page_judgment.page_number:03d}.json"
                    page_judgment.save(page_path)

                # Save summary
                summary_path = judge_dir / "summary.json"
                with open(summary_path, "w", encoding="utf-8") as f:
                    json.dump(ext_judgment.to_dict(), f, indent=2, ensure_ascii=False)

                logger.info(
                    "Judgments saved",
                    judge_id=judge_id,
                    anon_id=anon_id,
                    pages=len(ext_judgment.page_judgments),
                )

        # Update checkpoint
        checkpoint_manager.advance_phase("judging_complete")
        checkpoint_manager.force_save()

        logger.info("Judging complete")

    finally:
        orchestrator.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Run LLM judging")
    parser.add_argument(
        "--run-id",
        type=str,
        required=True,
        help="Run ID to judge",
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
        "--resume",
        action="store_true",
        help="Resume from checkpoint",
    )

    args = parser.parse_args()

    run_dir = args.results_dir / args.run_id

    if not run_dir.exists():
        logger.error("Run directory not found", path=str(run_dir))
        sys.exit(1)

    run_judging(run_dir, args.config.resolve(), args.resume)


if __name__ == "__main__":
    main()
