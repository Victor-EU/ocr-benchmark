#!/usr/bin/env python3
"""Run reference benchmark comparing all extractors to Landing AI.

This script:
1. Loads all extraction results
2. Uses Landing AI (E06) as the reference/gold standard
3. Compares all other extractors against Landing AI using:
   - Automated metrics (CER, WER, text similarity)
   - GPT-5.2 with thinking for semantic comparison
4. Produces rankings where Landing AI = 100

Usage:
    python _07_reference_benchmark.py --run-id <run_id>
    python _07_reference_benchmark.py --run-id <run_id> --no-llm  # Skip LLM comparison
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

from src.models.extraction import FullExtractionResult
from src.comparison.reference_scorer import ReferenceScorer, ReferenceBenchmarkResults

import structlog

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ]
)
logger = structlog.get_logger()


def load_extractions(extractions_dir: Path) -> dict[str, FullExtractionResult]:
    """Load all extraction results."""
    extractions: dict[str, FullExtractionResult] = {}

    for ext_dir in extractions_dir.iterdir():
        if ext_dir.is_dir():
            extraction_file = ext_dir / "full_extraction.json"
            if extraction_file.exists():
                extraction = FullExtractionResult.load(extraction_file)
                extractions[extraction.extractor_id] = extraction
                logger.info(
                    "Loaded extraction",
                    extractor_id=extraction.extractor_id,
                    extractor_name=extraction.extractor_name,
                    pages=len(extraction.pages),
                )

    return extractions


def save_results(
    results: ReferenceBenchmarkResults,
    output_dir: Path,
) -> None:
    """Save reference benchmark results."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save full results JSON
    results_path = output_dir / "reference_benchmark_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results.to_dict(), f, indent=2, ensure_ascii=False)

    # Save rankings CSV
    csv_path = output_dir / "reference_rankings.csv"
    with open(csv_path, "w") as f:
        f.write("rank,extractor_id,extractor_name,final_score,text_metrics,table_metrics,llm_score,is_reference\n")
        for score in results.rankings:
            f.write(
                f"{score.rank},{score.extractor_id},{score.extractor_name},"
                f"{score.final_score:.2f},{score.mean_text_metrics:.2f},"
                f"{score.mean_table_metrics:.2f},{score.mean_llm_score:.2f},"
                f"{score.is_reference}\n"
            )

    # Save per-page scores CSV
    page_csv_path = output_dir / "reference_per_page_scores.csv"
    with open(page_csv_path, "w") as f:
        f.write("extractor_id,page_number,final_score,text_metrics,table_metrics,llm_score\n")
        for score in results.rankings:
            if not score.is_reference:
                for page_score in score.page_scores:
                    f.write(
                        f"{score.extractor_id},{page_score.page_number},"
                        f"{page_score.final_score:.2f},{page_score.text_metrics_score:.2f},"
                        f"{page_score.table_metrics_score:.2f},{page_score.llm_comparison_score:.2f}\n"
                    )

    logger.info("Results saved", dir=str(output_dir))


def generate_report_html(results: ReferenceBenchmarkResults, output_dir: Path) -> None:
    """Generate HTML report for reference benchmark."""
    # Build rows
    rows = ""
    for score in results.rankings:
        medal = "🥇" if score.rank == 1 else "🥈" if score.rank == 2 else "🥉" if score.rank == 3 else ""
        ref_badge = " (Reference)" if score.is_reference else ""

        rows += f"""
        <tr class="{'reference-row' if score.is_reference else ''}">
            <td>{medal} {score.rank}</td>
            <td>{score.extractor_name}{ref_badge}</td>
            <td><strong>{score.final_score:.1f}</strong></td>
            <td>{score.mean_text_metrics:.1f}</td>
            <td>{score.mean_table_metrics:.1f}</td>
            <td>{score.mean_llm_score:.1f}</td>
            <td>{score.score_std_dev:.2f}</td>
        </tr>
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Reference Benchmark Results - {results.run_id}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }}
        .header {{
            background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 20px;
        }}
        .info-box {{
            background: #fff;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
            border-left: 4px solid #e74c3c;
        }}
        .weights {{
            display: flex;
            gap: 20px;
            margin-top: 10px;
        }}
        .weight-item {{
            background: #f8f9fa;
            padding: 10px 15px;
            border-radius: 5px;
        }}
        table {{
            width: 100%;
            background: white;
            border-collapse: collapse;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        th, td {{
            padding: 15px;
            text-align: left;
            border-bottom: 1px solid #eee;
        }}
        th {{
            background: #e74c3c;
            color: white;
        }}
        tr:hover {{
            background: #f8f9fa;
        }}
        .reference-row {{
            background: #fff3cd;
        }}
        .reference-row:hover {{
            background: #ffeeba;
        }}
        .meta {{
            color: #666;
            font-size: 0.9em;
            margin-top: 20px;
        }}
        .explanation {{
            background: #e8f4f8;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>Reference Benchmark Results</h1>
        <p>Run ID: {results.run_id} | Compared against: {results.reference_extractor_name}</p>
    </div>

    <div class="explanation">
        <h3>How This Benchmark Works</h3>
        <p>All extractors are compared against <strong>{results.reference_extractor_name}</strong> (the reference/gold standard).</p>
        <p>The reference extractor always gets a score of <strong>100</strong>. Other extractors are scored based on how similar their output is to the reference.</p>
        <div class="weights">
            <div class="weight-item">
                <strong>Text Metrics:</strong> {results.weights.get('text_metrics', 0.3) * 100:.0f}%
            </div>
            <div class="weight-item">
                <strong>Table Metrics:</strong> {results.weights.get('table_metrics', 0.1) * 100:.0f}%
            </div>
            <div class="weight-item">
                <strong>LLM Comparison:</strong> {results.weights.get('llm_comparison', 0.6) * 100:.0f}%
            </div>
        </div>
    </div>

    <div class="info-box">
        <h2>Reference: {results.reference_extractor_name}</h2>
        <p>Score: <strong>100.0</strong> (by definition)</p>
        <p>This is the gold standard against which all other extractors are compared.</p>
    </div>

    <h2>Rankings</h2>
    <table>
        <thead>
            <tr>
                <th>Rank</th>
                <th>Extractor</th>
                <th>Final Score</th>
                <th>Text Metrics</th>
                <th>Table Metrics</th>
                <th>LLM Score</th>
                <th>Std Dev</th>
            </tr>
        </thead>
        <tbody>
            {rows}
        </tbody>
    </table>

    <div class="meta">
        <p>Total Pages: {results.total_pages} | Extractors Compared: {results.extractors_compared}</p>
        <p>Total Comparison Cost: ${results.total_comparison_cost_usd:.2f} | Runtime: {results.total_runtime_seconds:.0f}s</p>
        <p>Generated at: {datetime.now().isoformat()}</p>
    </div>
</body>
</html>
"""

    report_path = output_dir / "reference_benchmark_report.html"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)

    logger.info("HTML report generated", path=str(report_path))


def run_reference_benchmark(
    run_dir: Path,
    reference_extractor_id: str = "E06",
    use_llm: bool = True,
    weights: dict[str, float] | None = None,
) -> None:
    """
    Run reference benchmark.

    Args:
        run_dir: Run directory containing extractions
        reference_extractor_id: ID of reference extractor (default: E06 = Landing AI)
        use_llm: Whether to use LLM comparison
        weights: Optional custom weights
    """
    extractions_dir = run_dir / "extractions"
    output_dir = run_dir / "reference_benchmark"

    if not extractions_dir.exists():
        logger.error("Extractions directory not found", path=str(extractions_dir))
        sys.exit(1)

    # Load extractions
    logger.info("Loading extractions")
    extractions = load_extractions(extractions_dir)

    if not extractions:
        logger.error("No extractions found")
        sys.exit(1)

    if reference_extractor_id not in extractions:
        logger.error(
            "Reference extractor not found",
            reference=reference_extractor_id,
            available=list(extractions.keys()),
        )
        sys.exit(1)

    # Create scorer
    judge_config = {
        "model": "gpt-5.2",
        "reasoning_effort": "high",
    }

    scorer = ReferenceScorer(
        reference_extractor_id=reference_extractor_id,
        weights=weights,
        judge_config=judge_config,
    )

    # Run benchmark
    logger.info(
        "Running reference benchmark",
        reference=reference_extractor_id,
        use_llm=use_llm,
    )

    results = scorer.score_all(
        extractions=extractions,
        run_id=run_dir.name,
        use_llm=use_llm,
    )

    # Save results
    save_results(results, output_dir)
    generate_report_html(results, output_dir)

    # Print results
    print("\n" + "=" * 70)
    print("REFERENCE BENCHMARK RESULTS")
    print(f"Reference: {results.reference_extractor_name} (Score: 100)")
    print("=" * 70)

    for score in results.rankings:
        medal = "🥇" if score.rank == 1 else "🥈" if score.rank == 2 else "🥉" if score.rank == 3 else "  "
        ref_marker = " [REF]" if score.is_reference else ""
        print(
            f"{medal} #{score.rank}: {score.extractor_name:20}{ref_marker:6} - "
            f"Score: {score.final_score:5.1f}/100 - "
            f"Text: {score.mean_text_metrics:5.1f} - "
            f"LLM: {score.mean_llm_score:5.1f}"
        )

    print("=" * 70)
    print(f"Total Pages: {results.total_pages}")
    print(f"Comparison Cost: ${results.total_comparison_cost_usd:.2f}")
    print(f"Runtime: {results.total_runtime_seconds:.0f}s")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Run reference benchmark comparing extractors to Landing AI"
    )
    parser.add_argument(
        "--run-id",
        type=str,
        required=True,
        help="Run ID to benchmark",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).parent.parent / "results",
        help="Results directory",
    )
    parser.add_argument(
        "--reference",
        type=str,
        default="E06",
        help="Reference extractor ID (default: E06 = Landing AI)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip LLM comparison (use only automated metrics)",
    )
    parser.add_argument(
        "--text-weight",
        type=float,
        default=0.30,
        help="Weight for text metrics (default: 0.30)",
    )
    parser.add_argument(
        "--table-weight",
        type=float,
        default=0.10,
        help="Weight for table metrics (default: 0.10)",
    )
    parser.add_argument(
        "--llm-weight",
        type=float,
        default=0.60,
        help="Weight for LLM comparison (default: 0.60)",
    )

    args = parser.parse_args()

    run_dir = args.results_dir / args.run_id

    if not run_dir.exists():
        logger.error("Run directory not found", path=str(run_dir))
        sys.exit(1)

    # Build weights
    weights = {
        "text_metrics": args.text_weight,
        "table_metrics": args.table_weight,
        "llm_comparison": args.llm_weight if not args.no_llm else 0.0,
    }

    # Normalize if no LLM
    if args.no_llm:
        total = weights["text_metrics"] + weights["table_metrics"]
        weights["text_metrics"] /= total
        weights["table_metrics"] /= total

    run_reference_benchmark(
        run_dir=run_dir,
        reference_extractor_id=args.reference,
        use_llm=not args.no_llm,
        weights=weights,
    )


if __name__ == "__main__":
    main()
