#!/usr/bin/env python3
"""
Run LlamaParse extraction on the Lufthansa Annual Report (v2 - Page-Level).

Uses get_json() method to get proper page-level extraction with correct alignment.

Usage:
    python run_llamaparse_extraction_v2.py                    # Full extraction
    python run_llamaparse_extraction_v2.py --tier agentic     # Use agentic tier
    python run_llamaparse_extraction_v2.py --pages 1-50       # Test on first 50 pages
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
import structlog

load_dotenv()

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ]
)
logger = structlog.get_logger()


# LlamaParse Configuration
DEFAULT_TIER = "agentic"  # Options: fast, cost_effective, agentic, agentic_plus
RESULT_TYPE = "markdown"

# Pricing (LlamaParse as of Feb 2026)
PRICING_PER_PAGE = {
    "fast": 0.001,
    "cost_effective": 0.003,
    "agentic": 0.006,
    "agentic_plus": 0.01,
}


def extract_tables_from_markdown(content: str) -> List[Dict]:
    """Extract table data from markdown content."""
    tables = []

    lines = content.split("\n")
    table_lines = []
    in_table = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            in_table = True
            table_lines.append(stripped)
        elif in_table:
            if table_lines:
                tables.append({
                    "markdown": "\n".join(table_lines),
                    "rows": len([l for l in table_lines if not l.replace("|", "").replace("-", "").strip() == ""]),
                })
            table_lines = []
            in_table = False

    if table_lines:
        tables.append({
            "markdown": "\n".join(table_lines),
            "rows": len([l for l in table_lines if not l.replace("|", "").replace("-", "").strip() == ""]),
        })

    return tables


def extract_figures_from_markdown(content: str) -> List[Dict]:
    """Extract figure markers from markdown content."""
    figures = []
    pattern = r"\[(?:FIGURE|IMAGE|CHART|DIAGRAM):\s*([^\]]+)\]"
    matches = re.findall(pattern, content, re.IGNORECASE)
    for match in matches:
        figures.append({"description": match.strip()})
    return figures


def markdown_to_plain(markdown: str) -> str:
    """Convert markdown to plain text."""
    text = markdown
    # Remove heading markers
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Remove bold/italic
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    # Remove links
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text.strip()


def run_llamaparse_extraction(
    pdf_path: Path,
    output_dir: Path,
    api_key: str,
    tier: str = DEFAULT_TIER,
    page_range: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """
    Run LlamaParse extraction on a PDF document using page-level JSON output.

    Args:
        pdf_path: Path to PDF file
        output_dir: Directory to save results
        api_key: LlamaParse API key
        tier: Parsing tier (fast, cost_effective, agentic, agentic_plus)
        page_range: Optional (start, end) to limit pages

    Returns:
        Full extraction result dict
    """
    started_at = datetime.now()

    logger.info("Starting LlamaParse extraction (v2 - Page-Level)",
                pdf=str(pdf_path),
                tier=tier,
                page_range=page_range)

    # Import LlamaParse
    try:
        from llama_parse import LlamaParse
    except ImportError:
        raise ImportError("Please install llama-parse: pip install llama-parse")

    # Configure parser with page-level options
    parser_kwargs = {
        "api_key": api_key,
        "result_type": RESULT_TYPE,
        "split_by_page": True,  # Ensure page-level splitting
        "verbose": True,
        "language": "en",
    }

    # Add tier-specific settings
    if tier in ["agentic", "agentic_plus"]:
        parser_kwargs["premium_mode"] = True
    if tier == "agentic_plus":
        parser_kwargs["tier"] = "agentic_plus"

    parser = LlamaParse(**parser_kwargs)

    # Parse the document using get_json for page-level data
    start_time = time.time()

    try:
        logger.info("Calling LlamaParse API with get_json()...")

        # Use get_json() to get page-level results
        json_results = parser.get_json(str(pdf_path))

        parsing_time = (time.time() - start_time) * 1000
        logger.info("LlamaParse completed",
                    num_results=len(json_results),
                    time_ms=parsing_time)

    except Exception as e:
        logger.error("LlamaParse failed", error=str(e))
        raise

    # Extract pages from JSON result
    if not json_results or "pages" not in json_results[0]:
        raise ValueError("No pages found in LlamaParse result")

    all_pages = json_results[0]["pages"]
    job_metadata = json_results[0].get("job_metadata", {})
    job_id = json_results[0].get("job_id", "unknown")

    logger.info("Extracted pages from JSON",
                total_pages=len(all_pages),
                job_id=job_id)

    # Apply page range filter if specified
    if page_range:
        start_idx = page_range[0] - 1
        end_idx = page_range[1]
        all_pages = all_pages[start_idx:end_idx]
        logger.info("Filtered to page range", start=page_range[0], end=page_range[1])

    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(exist_ok=True)

    # Process each page
    pages = []
    full_text_parts = []
    full_markdown_parts = []
    per_page_time = parsing_time / len(all_pages) if all_pages else 0
    per_page_cost = PRICING_PER_PAGE.get(tier, 0.003)

    for page_data in all_pages:
        page_num = page_data.get("page", 0)

        # Get content from page data
        markdown_content = page_data.get("md", "") or ""
        text_content = page_data.get("text", "") or ""
        confidence = page_data.get("confidence")
        images = page_data.get("images", [])
        charts = page_data.get("charts", [])

        # If text is empty, derive from markdown
        if not text_content and markdown_content:
            text_content = markdown_to_plain(markdown_content)

        # Extract tables and figures
        tables = extract_tables_from_markdown(markdown_content)
        figures = extract_figures_from_markdown(markdown_content)

        # Add image/chart info to figures
        for img in images:
            figures.append({
                "type": "image",
                "name": img.get("name", ""),
                "height": img.get("height"),
                "width": img.get("width"),
            })
        for chart in charts:
            figures.append({
                "type": "chart",
                "name": chart.get("name", ""),
            })

        page_result = {
            "text": text_content,
            "markdown": markdown_content,
            "tables": tables,
            "figures": figures,
            "confidence": confidence,
            "word_count": len(text_content.split()) if text_content else 0,
            "char_count": len(text_content) if text_content else 0,
            "bounding_boxes": None,
            "error": None,
            "extraction_time_ms": per_page_time,
            "estimated_cost_usd": per_page_cost,
            "page_number": page_num,
            "width": page_data.get("width"),
            "height": page_data.get("height"),
            "parsing_mode": page_data.get("parsingMode"),
        }

        # Save individual page JSON
        page_json_path = pages_dir / f"page_{page_num:03d}.json"
        with open(page_json_path, 'w', encoding='utf-8') as f:
            json.dump(page_result, f, indent=2, ensure_ascii=False)

        pages.append(page_result)
        if text_content:
            full_text_parts.append(text_content)
        if markdown_content:
            full_markdown_parts.append(f"<!-- Page {page_num} -->\n{markdown_content}")

    completed_at = datetime.now()
    total_cost = len(all_pages) * per_page_cost

    # Build full extraction result
    full_result = {
        "run_id": f"llamaparse_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "extractor_id": "E10",
        "extractor_name": "LlamaParse",
        "extractor_version": "v2_page_level",
        "document_name": "Lufthansa annual report.pdf",
        "document_path": str(pdf_path),
        "full_text": "\n\n".join(full_text_parts),
        "full_markdown": "\n\n".join(full_markdown_parts),
        "full_html": None,
        "pages": pages,
        "page_alignment_method": "native_page_level",
        "page_alignment_confidence": 1.0,  # Native page alignment
        "tables": [],
        "figures": [],
        "sections": [],
        "metadata_extracted": {
            "tier": tier,
            "result_type": RESULT_TYPE,
            "job_id": job_id,
            "job_metadata": job_metadata,
        },
        "input_mode": "pdf",
        "total_pages": len(pages),
        "successful_pages": sum(1 for p in pages if p.get("text") or p.get("markdown")),
        "failed_pages": sum(1 for p in pages if not p.get("text") and not p.get("markdown")),
        "started_at": started_at.isoformat(),
        "completed_at": completed_at.isoformat(),
        "processing_time_ms": parsing_time,
        "time_per_page_ms": per_page_time,
        "estimated_cost_usd": total_cost,
        "gpu_memory_mb": None,
        "raw_api_response": None,
        "raw_output_format": "json_pages",
        "errors": [],
        "warnings": [],
        "success_rate": sum(1 for p in pages if p.get("text") or p.get("markdown")) / len(pages) if pages else 0,
    }

    # Save full extraction result
    full_json_path = output_dir / "full_extraction.json"
    with open(full_json_path, 'w', encoding='utf-8') as f:
        json.dump(full_result, f, indent=2, ensure_ascii=False)

    # Save full text as markdown
    md_path = output_dir / "full_extraction.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("\n\n".join(full_markdown_parts))

    # Save raw JSON result for debugging
    raw_json_path = output_dir / "raw_llamaparse_result.json"
    with open(raw_json_path, 'w', encoding='utf-8') as f:
        # Save without pages content to reduce size
        raw_save = {
            "job_id": job_id,
            "job_metadata": job_metadata,
            "total_pages": len(all_pages),
            "file_path": str(pdf_path),
        }
        json.dump(raw_save, f, indent=2, ensure_ascii=False)

    logger.info(
        "Extraction complete",
        total_pages=len(pages),
        successful=full_result["successful_pages"],
        total_cost_usd=f"${total_cost:.2f}",
        time_per_page_ms=f"{per_page_time:.0f}",
        alignment="native_page_level",
    )

    return full_result


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run LlamaParse extraction (v2 - Page-Level)")
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path(__file__).parent.parent / "datasets" / "lufthansa_annual_report" / "full.pdf",
        help="Path to PDF file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for results (default: auto-generated)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="LlamaParse API key (or set LLAMA_CLOUD_API_KEY env var)",
    )
    parser.add_argument(
        "--tier",
        type=str,
        choices=["fast", "cost_effective", "agentic", "agentic_plus"],
        default=DEFAULT_TIER,
        help=f"Parsing tier (default: {DEFAULT_TIER})",
    )
    parser.add_argument(
        "--pages",
        type=str,
        default=None,
        help="Page range (e.g., '1-50')",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without making API calls",
    )

    args = parser.parse_args()

    # Get API key
    api_key = args.api_key or os.environ.get("LLAMA_CLOUD_API_KEY")
    if not api_key and not args.dry_run:
        raise ValueError("API key required. Use --api-key or set LLAMA_CLOUD_API_KEY")

    # Parse page range
    page_range = None
    if args.pages:
        parts = args.pages.split("-")
        page_range = (int(parts[0]), int(parts[1]))

    # Set output directory
    if args.output_dir:
        output_dir = args.output_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(__file__).parent.parent / "results" / f"llamaparse_v2_{timestamp}"

    if args.dry_run:
        print(f"Would extract from: {args.pdf}")
        print(f"Would save to: {output_dir}")
        print(f"Tier: {args.tier}")
        print(f"Page range: {page_range or 'all'}")
        print(f"Estimated cost: ${403 * PRICING_PER_PAGE[args.tier]:.2f} (for 403 pages)")
        return

    # Run extraction
    result = run_llamaparse_extraction(
        pdf_path=args.pdf,
        output_dir=output_dir,
        api_key=api_key,
        tier=args.tier,
        page_range=page_range,
    )

    # Print summary
    print("\n" + "=" * 60)
    print("=== LlamaParse Extraction Summary (v2) ===")
    print("=" * 60)
    print(f"Extractor: {result['extractor_name']} (ID: {result['extractor_id']})")
    print(f"Alignment: {result['page_alignment_method']}")
    print(f"Total Pages: {result['total_pages']}")
    print(f"Successful: {result['successful_pages']}")
    print(f"Processing Time: {result['processing_time_ms']/1000:.1f}s ({result['time_per_page_ms']:.0f}ms/page)")
    print(f"Estimated Cost: ${result['estimated_cost_usd']:.2f}")
    print(f"Full Text Length: {len(result['full_text']):,} chars")
    print(f"Output: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
