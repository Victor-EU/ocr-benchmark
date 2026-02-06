#!/usr/bin/env python3
"""
Run LLM Judge Evaluation on extractions.

Uses Gemini 3 Pro as the primary judge to evaluate all extractors
against reference page images.

Usage:
    python run_llm_judge.py
    python run_llm_judge.py --pages 1-50  # Quick test
    python run_llm_judge.py --extractor E07  # Single extractor
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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


# Extractor configurations
EXTRACTORS = {
    "E01": {"name": "PyMuPDF", "dir": "comparison_20260130/extractions/E01"},
    "E02": {"name": "Tesseract", "dir": "tesseract_20260202"},
    "E03": {"name": "Docling", "dir": "comparison_20260130/extractions/E03"},
    "E06": {"name": "Landing AI", "dir": "comparison_20260130/extractions/E06"},
    "E07": {"name": "GPT-5.2", "dir": "gpt52_20260202"},
    "E08": {"name": "Gemini 2.5 Flash", "dir": "E08_20260202"},
    "E09": {"name": "Gemini 3 Pro Preview", "dir": "E09_20260202"},
    "E10": {"name": "LlamaParse", "dir": "llamaparse_v2_20260204_172546"},
    "E11": {"name": "Gemini 3 Flash Preview", "dir": "E11_20260202"},
    "E12": {"name": "ABBYY", "dir": "abbyy_20260205"},
}

# Cross-judge rules for Gemini 3 Pro judge
# Same-family models get reduced weight (but still judged)
REDUCED_WEIGHT_EXTRACTORS = ["E08", "E09", "E11"]  # All Gemini extractors


def load_page_extraction(page_file: Path) -> dict:
    """Load a page extraction from JSON file."""
    with open(page_file, "r", encoding="utf-8") as f:
        return json.load(f)


def get_reference_image_path(images_dir: Path, page_num: int) -> Optional[Path]:
    """Get path to reference image for a page."""
    path = images_dir / f"page_{page_num:03d}.png"
    return path if path.exists() else None


def judge_page(
    client,
    model: str,
    page_data: dict,
    reference_image_path: Optional[Path],
    extractor_id: str,
    extractor_name: str,
) -> dict:
    """Judge a single page extraction."""
    from google.genai import types

    page_num = page_data.get("page_number", 0)
    extracted_text = page_data.get("markdown") or page_data.get("text") or ""

    if not extracted_text.strip():
        return {
            "page_number": page_num,
            "extractor_id": extractor_id,
            "error": "Empty extraction",
            "scores": {},
        }

    # Build content parts
    parts = []

    # Add reference image if available
    if reference_image_path and reference_image_path.exists():
        with open(reference_image_path, "rb") as f:
            image_data = f.read()

        parts.append(types.Part.from_text(
            text="## Reference Document Image\nThis is the original page that was processed:"
        ))
        parts.append(types.Part.from_bytes(
            data=image_data,
            mime_type="image/png",
        ))

    # Add extracted text
    parts.append(types.Part.from_text(
        text=f"## Extracted Text\nThis is the OCR extraction to evaluate:\n\n```\n{extracted_text[:8000]}\n```"
    ))

    # Add evaluation prompt
    eval_prompt = """
You are an expert OCR quality evaluator. Compare the extracted text against the reference image and evaluate on these dimensions:

1. **Text Completeness** (1-10): How much of the visible text was captured?
   - 10: All text extracted
   - 7-9: Minor omissions
   - 4-6: Significant gaps
   - 1-3: Major content missing

2. **Text Accuracy** (1-10): How accurate is the extracted text?
   - 10: Perfect accuracy
   - 7-9: Minor errors (typos, spacing)
   - 4-6: Moderate errors affecting readability
   - 1-3: Many errors, corrupted text

3. **Table Extraction** (1-10 or N/A): If tables present, how well were they captured?
   - 10: Perfect table structure and data
   - 7-9: Minor alignment or data issues
   - 4-6: Structure partially preserved
   - 1-3: Tables broken or unreadable
   - N/A: No tables on this page

4. **Layout Understanding** (1-10): How well is the document structure preserved?
   - 10: Perfect structure (headings, lists, sections)
   - 7-9: Minor structure issues
   - 4-6: Some structure lost
   - 1-3: Structure largely lost

5. **Structure Bonus** (0-3): Extra credit for:
   - Markdown formatting (+1)
   - Figure/chart descriptions (+1)
   - Preserved reading order (+1)

IMPORTANT: Respond ONLY with a valid JSON object:
{
  "text_completeness": {"score": <1-10>, "reasoning": "<brief explanation>"},
  "text_accuracy": {"score": <1-10>, "reasoning": "<brief explanation>"},
  "table_extraction": {"score": <1-10>, "is_na": <true/false>, "reasoning": "<brief explanation>"},
  "layout_understanding": {"score": <1-10>, "reasoning": "<brief explanation>"},
  "structure_bonus": {"score": <0-3>, "reasoning": "<brief explanation>"},
  "overall_reasoning": "<1-2 sentence summary>"
}
"""
    parts.append(types.Part.from_text(text=eval_prompt))

    try:
        # Build generation config
        gen_config = types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
        )

        # Make API call
        response = client.models.generate_content(
            model=model,
            contents=[types.Content(parts=parts)],
            config=gen_config,
        )

        # Parse response
        response_text = response.text or "{}"
        response_text = response_text.strip()

        # Clean up markdown if present
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.startswith("```"):
            response_text = response_text[3:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]

        evaluation = json.loads(response_text.strip())

        # Get token usage
        input_tokens = 0
        output_tokens = 0
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            input_tokens = response.usage_metadata.prompt_token_count or 0
            output_tokens = response.usage_metadata.candidates_token_count or 0

        return {
            "page_number": page_num,
            "extractor_id": extractor_id,
            "extractor_name": extractor_name,
            "scores": evaluation,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "error": None,
        }

    except Exception as e:
        logger.error("Judging failed", page=page_num, extractor=extractor_id, error=str(e))
        return {
            "page_number": page_num,
            "extractor_id": extractor_id,
            "error": str(e),
            "scores": {},
        }


def run_judge_evaluation(
    results_dir: Path,
    images_dir: Path,
    output_dir: Path,
    page_range: Optional[Tuple[int, int]] = None,
    page_list: Optional[List[int]] = None,
    extractors_to_test: Optional[List[str]] = None,
) -> Dict:
    """Run LLM judge evaluation on all extractors."""
    from google import genai
    import os

    # Initialize client
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not set")

    client = genai.Client(api_key=api_key)
    model = "gemini-3-pro-preview"  # Use preview model (gemini-3-pro not yet generally available)

    logger.info("Starting LLM Judge Evaluation", model=model)

    # Determine extractors to test
    test_extractors = extractors_to_test or list(EXTRACTORS.keys())

    # Results storage
    all_results = {}
    total_cost = 0.0

    # Gemini 3 Pro pricing
    INPUT_COST_PER_1M = 2.00
    OUTPUT_COST_PER_1M = 12.00

    for ext_id in test_extractors:
        if ext_id not in EXTRACTORS:
            logger.warning("Unknown extractor", extractor=ext_id)
            continue

        ext_config = EXTRACTORS[ext_id]
        ext_name = ext_config["name"]
        ext_dir = results_dir / ext_config["dir"] / "pages"

        if not ext_dir.exists():
            logger.warning("Extractor pages not found", extractor=ext_id, dir=str(ext_dir))
            continue

        logger.info("Evaluating extractor", extractor=ext_id, name=ext_name)

        # Load pages
        page_files = sorted(ext_dir.glob("page_*.json"))

        # Apply page filter (list takes precedence over range)
        if page_list:
            page_set = set(page_list)
            page_files = [
                f for f in page_files
                if int(f.stem.split("_")[-1]) in page_set
            ]
        elif page_range:
            page_files = [
                f for f in page_files
                if page_range[0] <= int(f.stem.split("_")[-1]) <= page_range[1]
            ]

        logger.info("Pages to evaluate", count=len(page_files))

        ext_results = []
        ext_input_tokens = 0
        ext_output_tokens = 0

        for i, page_file in enumerate(page_files):
            page_num = int(page_file.stem.split("_")[-1])
            page_data = load_page_extraction(page_file)

            # Get reference image
            ref_image = get_reference_image_path(images_dir, page_num)

            logger.info(f"Judging page {page_num} ({i+1}/{len(page_files)})")

            result = judge_page(
                client, model, page_data, ref_image, ext_id, ext_name
            )

            ext_results.append(result)
            ext_input_tokens += result.get("input_tokens", 0)
            ext_output_tokens += result.get("output_tokens", 0)

            # Log progress
            if result.get("scores"):
                scores = result["scores"]
                text_score = scores.get("text_completeness", {}).get("score", "?")
                table_score = scores.get("table_extraction", {}).get("score", "N/A")
                if scores.get("table_extraction", {}).get("is_na"):
                    table_score = "N/A"
                logger.info(f"  -> Text: {text_score}, Tables: {table_score}")
            else:
                logger.warning(f"  -> Failed: {result.get('error', 'unknown')}")

            # Rate limiting
            time.sleep(0.5)

        # Calculate cost for this extractor
        ext_cost = (ext_input_tokens / 1_000_000 * INPUT_COST_PER_1M +
                    ext_output_tokens / 1_000_000 * OUTPUT_COST_PER_1M)
        total_cost += ext_cost

        # Calculate average scores
        valid_results = [r for r in ext_results if r.get("scores")]

        avg_scores = {}
        if valid_results:
            for dim in ["text_completeness", "text_accuracy", "table_extraction", "layout_understanding", "structure_bonus"]:
                scores = []
                for r in valid_results:
                    dim_data = r["scores"].get(dim, {})
                    if not dim_data.get("is_na", False) and "score" in dim_data:
                        scores.append(dim_data["score"])
                if scores:
                    avg_scores[dim] = sum(scores) / len(scores)

        all_results[ext_id] = {
            "name": ext_name,
            "pages_evaluated": len(ext_results),
            "successful": len(valid_results),
            "failed": len(ext_results) - len(valid_results),
            "average_scores": avg_scores,
            "input_tokens": ext_input_tokens,
            "output_tokens": ext_output_tokens,
            "cost_usd": ext_cost,
            "page_results": ext_results,
            "is_reduced_weight": ext_id in REDUCED_WEIGHT_EXTRACTORS,
        }

        logger.info(
            "Extractor evaluation complete",
            extractor=ext_id,
            successful=len(valid_results),
            failed=len(ext_results) - len(valid_results),
            cost=f"${ext_cost:.2f}",
        )

    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save full results
    results_path = output_dir / "llm_judge_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "model": model,
            "total_cost_usd": total_cost,
            "extractors": all_results,
        }, f, indent=2)

    logger.info("Results saved", path=str(results_path))

    # Generate summary report
    generate_summary_report(all_results, output_dir, total_cost)

    return all_results


def generate_summary_report(results: Dict, output_dir: Path, total_cost: float):
    """Generate a markdown summary report."""
    report_path = output_dir / "llm_judge_report.md"

    lines = [
        "# LLM Judge Evaluation Results",
        "",
        f"**Judge Model**: Gemini 3 Pro (with thinking)",
        f"**Total Cost**: ${total_cost:.2f}",
        f"**Timestamp**: {datetime.now().isoformat()}",
        "",
        "---",
        "",
        "## Summary Scores",
        "",
        "| Extractor | Text Complete | Text Accuracy | Tables | Layout | Bonus | Weight |",
        "|-----------|---------------|---------------|--------|--------|-------|--------|",
    ]

    for ext_id, data in sorted(results.items()):
        avg = data["average_scores"]
        weight = "0.5x" if data["is_reduced_weight"] else "1.0x"

        text_comp = f"{avg.get('text_completeness', 0):.1f}" if avg.get('text_completeness') else "N/A"
        text_acc = f"{avg.get('text_accuracy', 0):.1f}" if avg.get('text_accuracy') else "N/A"
        tables = f"{avg.get('table_extraction', 0):.1f}" if avg.get('table_extraction') else "N/A"
        layout = f"{avg.get('layout_understanding', 0):.1f}" if avg.get('layout_understanding') else "N/A"
        bonus = f"{avg.get('structure_bonus', 0):.1f}" if avg.get('structure_bonus') else "N/A"

        lines.append(f"| {data['name']} | {text_comp} | {text_acc} | {tables} | {layout} | {bonus} | {weight} |")

    lines.extend([
        "",
        "## Weighted Final Scores",
        "",
        "| Extractor | Raw Score | Weighted Score | Pages |",
        "|-----------|-----------|----------------|-------|",
    ])

    for ext_id, data in sorted(results.items()):
        avg = data["average_scores"]
        weight_factor = 0.5 if data["is_reduced_weight"] else 1.0

        # Calculate weighted score
        raw_score = 0
        if avg:
            raw_score = (
                avg.get("text_completeness", 0) * 0.25 +
                avg.get("text_accuracy", 0) * 0.25 +
                avg.get("table_extraction", 7) * 0.20 +  # Default 7 if no tables
                avg.get("layout_understanding", 0) * 0.20 +
                avg.get("structure_bonus", 0) * 3.33 * 0.10  # Normalize 0-3 to 0-10
            )

        weighted_score = raw_score * weight_factor

        lines.append(
            f"| {data['name']} | {raw_score:.1f} | {weighted_score:.1f} | {data['pages_evaluated']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "*Note: Gemini extractors (E08, E09, E11) receive 0.5x weight due to same-family judge bias.*",
        "",
        "*Generated by LLM Judge Evaluation System*",
    ])

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    logger.info("Report saved", path=str(report_path))


def main():
    parser = argparse.ArgumentParser(description="Run LLM Judge Evaluation")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).parent.parent / "results",
        help="Directory containing extraction results",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path(__file__).parent.parent / "datasets" / "lufthansa_annual_report" / "pages",
        help="Directory containing reference page images",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent.parent / "analysis" / "llm_judge",
        help="Output directory for results",
    )
    parser.add_argument(
        "--pages",
        type=str,
        default=None,
        help="Page range to evaluate (e.g., '1-50')",
    )
    parser.add_argument(
        "--pages-list",
        type=str,
        default=None,
        help="Comma-separated list of specific pages to evaluate",
    )
    parser.add_argument(
        "--extractor",
        type=str,
        action="append",
        dest="extractors",
        help="Specific extractor(s) to evaluate",
    )

    args = parser.parse_args()

    # Parse page range or list
    page_range = None
    page_list = None

    if args.pages_list:
        try:
            page_list = [int(p.strip()) for p in args.pages_list.split(",")]
            logger.info("Using specific page list", count=len(page_list))
        except ValueError:
            logger.error("Invalid page list format", value=args.pages_list)
            sys.exit(1)
    elif args.pages:
        try:
            parts = args.pages.split("-")
            page_range = (int(parts[0]), int(parts[1]))
        except (ValueError, IndexError):
            logger.error("Invalid page range format", value=args.pages)
            sys.exit(1)

    run_judge_evaluation(
        results_dir=args.results_dir.resolve(),
        images_dir=args.images_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        page_range=page_range,
        page_list=page_list,
        extractors_to_test=args.extractors,
    )


if __name__ == "__main__":
    main()
