#!/usr/bin/env python3
"""Reveal mappings and calculate final scores.

This script:
1. Reveals the anonymous ID to extractor ID mapping
2. Applies cross-judge weighting rules
3. Calculates final scores
4. Produces rankings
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
from src.models.judgment import ExtractorJudgment, PageJudgment
from src.models.extraction import FullExtractionResult
from src.blinding.anonymizer import Revealer
from src.aggregation.scorer import CrossJudgeScorer

import structlog

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ]
)
logger = structlog.get_logger()


def load_judgments(judgments_dir: Path) -> dict[str, dict[str, ExtractorJudgment]]:
    """Load all judgments organized by judge and extractor."""
    all_judgments: dict[str, dict[str, ExtractorJudgment]] = {}

    for judge_dir in judgments_dir.iterdir():
        if judge_dir.is_dir():
            judge_id = judge_dir.name

            for anon_dir in judge_dir.iterdir():
                if anon_dir.is_dir():
                    anon_id = anon_dir.name

                    # Load summary if exists
                    summary_path = anon_dir / "summary.json"
                    if summary_path.exists():
                        with open(summary_path, "r", encoding="utf-8") as f:
                            data = json.load(f)
                        ext_judgment = ExtractorJudgment.from_dict(data)
                    else:
                        # Load individual page judgments
                        page_judgments = []
                        for page_file in sorted(anon_dir.glob("page_*.json")):
                            judgment = PageJudgment.load(page_file)
                            page_judgments.append(judgment)

                        ext_judgment = ExtractorJudgment(
                            extractor_id="",  # Will be filled after reveal
                            anon_id=anon_id,
                            judge_id=judge_id,
                            document_name="",
                            page_judgments=page_judgments,
                        )

                    if anon_id not in all_judgments:
                        all_judgments[anon_id] = {}
                    all_judgments[anon_id][judge_id] = ext_judgment

    return all_judgments


def reveal_and_score(
    run_dir: Path,
    config_path: Path,
) -> None:
    """
    Reveal mappings and calculate scores.

    Args:
        run_dir: Run directory
        config_path: Path to benchmark config
    """
    anonymized_dir = run_dir / "anonymized"
    judgments_dir = run_dir / "judgments"
    extractions_dir = run_dir / "extractions"
    scores_dir = run_dir / "scores"

    # Load config
    config = load_config(config_path)

    # Load mapping
    mapping_path = anonymized_dir / "mapping.json.enc"
    if not mapping_path.exists():
        mapping_path = anonymized_dir / "mapping.json"

    revealer = Revealer(mapping_path)
    mapping = revealer.reveal_all()

    logger.info("Revealed mapping", count=len(mapping))
    for anon_id, extractor_id in mapping.items():
        logger.info("Mapping", anon_id=anon_id, extractor_id=extractor_id)

    # Load judgments
    logger.info("Loading judgments")
    judgments_by_anon = load_judgments(judgments_dir)

    # Reorganize judgments by extractor ID
    judgments_by_extractor: dict[str, dict[str, ExtractorJudgment]] = {}
    for anon_id, judge_judgments in judgments_by_anon.items():
        extractor_id = mapping.get(anon_id)
        if extractor_id:
            judgments_by_extractor[extractor_id] = {}
            for judge_id, ext_judgment in judge_judgments.items():
                # Update extractor_id in judgment
                ext_judgment.extractor_id = extractor_id
                judgments_by_extractor[extractor_id][judge_id] = ext_judgment

    # Load extraction metadata and per-page data
    extractor_names: dict[str, str] = {}
    extraction_metadata: dict[str, dict] = {}
    all_page_extractions: dict[str, dict[int, dict]] = {}

    for ext_dir in extractions_dir.iterdir():
        if ext_dir.is_dir():
            extraction_file = ext_dir / "full_extraction.json"
            if extraction_file.exists():
                extraction = FullExtractionResult.load(extraction_file)
                extractor_names[extraction.extractor_id] = extraction.extractor_name
                extraction_metadata[extraction.extractor_id] = {
                    "processing_time_ms": extraction.processing_time_ms,
                    "estimated_cost_usd": extraction.estimated_cost_usd,
                    "success_rate": extraction.success_rate,
                }

                # Extract per-page metrics
                page_extractions: dict[int, dict] = {}
                for page in extraction.pages:
                    page_extractions[page.page_number] = {
                        "extraction_time_ms": page.extraction_time_ms,
                        "estimated_cost_usd": page.estimated_cost_usd,
                    }
                all_page_extractions[extraction.extractor_id] = page_extractions

    # Calculate scores
    logger.info("Calculating scores")
    scorer = CrossJudgeScorer(config)

    scores = scorer.calculate_all_scores(
        judgments_by_extractor,
        extractor_names,
        extraction_metadata,
        all_page_extractions,
    )

    # Get total pages
    total_pages = 0
    if judgments_by_extractor:
        first_ext = next(iter(judgments_by_extractor.values()))
        if first_ext:
            first_judge = next(iter(first_ext.values()))
            total_pages = len(first_judge.page_judgments)

    # Create benchmark results
    results = scorer.create_benchmark_results(
        run_id=run_dir.name,
        scores=scores,
        total_pages=total_pages,
        completed_at=datetime.now(),
    )

    # Save scores
    scores_dir.mkdir(exist_ok=True)

    # Save final rankings
    rankings_path = scores_dir / "final_rankings.json"
    with open(rankings_path, "w", encoding="utf-8") as f:
        json.dump([s.to_dict() for s in scores], f, indent=2, ensure_ascii=False)

    # Save raw scores
    raw_scores_path = scores_dir / "raw_scores.json"
    with open(raw_scores_path, "w", encoding="utf-8") as f:
        json.dump(results.to_dict(), f, indent=2, ensure_ascii=False)

    # Save per-page scores as CSV (with timing and cost)
    csv_path = scores_dir / "per_page_scores.csv"
    with open(csv_path, "w") as f:
        f.write("extractor_id,extractor_name,page_number,overall_score,extraction_time_ms,estimated_cost_usd\n")
        for score in scores:
            for page_score in score.page_scores:
                f.write(
                    f"{score.extractor_id},{score.extractor_name},{page_score.page_number},"
                    f"{page_score.overall_score:.4f},{page_score.extraction_time_ms:.2f},{page_score.estimated_cost_usd:.6f}\n"
                )

    logger.info("Scores saved", dir=str(scores_dir))

    # Print results
    print("\n" + "="*60)
    print("FINAL RANKINGS")
    print("="*60)

    for score in scores:
        medal = "🥇" if score.rank == 1 else "🥈" if score.rank == 2 else "🥉" if score.rank == 3 else "  "
        print(f"{medal} #{score.rank}: {score.extractor_name:20} - Score: {score.normalized_score:.1f}/100 - Cost: ${score.estimated_cost_usd:.4f}")

    print("="*60)
    print(f"Judge Agreement: {results.judge_agreement_score:.2f}")
    print(f"Total Pages: {results.total_pages}")
    print(f"Total Cost: ${results.total_cost_usd:.2f}")
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Reveal and calculate scores")
    parser.add_argument(
        "--run-id",
        type=str,
        required=True,
        help="Run ID to score",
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

    args = parser.parse_args()

    run_dir = args.results_dir / args.run_id

    if not run_dir.exists():
        logger.error("Run directory not found", path=str(run_dir))
        sys.exit(1)

    reveal_and_score(run_dir, args.config.resolve())


if __name__ == "__main__":
    main()
