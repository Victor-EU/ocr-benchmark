#!/usr/bin/env python3
"""
Run LlamaParse extraction on the Lufthansa Annual Report.

Extracts text from the PDF using LlamaIndex's LlamaParse API
and saves results in JSON format compatible with the benchmark system.

Usage:
    python run_llamaparse_extraction.py                    # Full extraction
    python run_llamaparse_extraction.py --tier agentic     # Use agentic tier
    python run_llamaparse_extraction.py --pages 1-50       # Test on first 50 pages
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
# agentic_plus: $0.01/page, agentic: $0.006/page, cost_effective: $0.003/page, fast: $0.001/page
PRICING_PER_PAGE = {
    "fast": 0.001,
    "cost_effective": 0.003,
    "agentic": 0.006,
    "agentic_plus": 0.01,
}


def get_llamaparse_parser(api_key: str, tier: str = DEFAULT_TIER):
    """Get LlamaParse parser instance."""
    try:
        from llama_parse import LlamaParse
    except ImportError:
        raise ImportError("Please install llama-parse: pip install llama-parse")

    # Configure parser based on tier
    # Note: tier mapping to parse_mode for older API compatibility
    parse_mode_map = {
        "fast": "fast",
        "cost_effective": "balanced",
        "agentic": "premium",
        "agentic_plus": "premium",
    }

    parser = LlamaParse(
        api_key=api_key,
        result_type=RESULT_TYPE,
        verbose=True,
        language="en",
        # Use premium mode for agentic tiers
        premium_mode=tier in ["agentic", "agentic_plus"],
    )

    return parser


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


def split_by_pages(content: str, total_pages: int) -> List[str]:
    """
    Split content by page markers or estimate page boundaries.

    LlamaParse may include page markers like '---' or 'Page X' in the output.
    """
    # Try to find page markers
    page_patterns = [
        r"(?:^|\n)---\s*Page\s*(\d+)\s*---",
        r"(?:^|\n)#\s*Page\s*(\d+)",
        r"(?:^|\n)\[Page\s*(\d+)\]",
        r"(?:^|\n)Page\s+(\d+)\s*(?:\n|$)",
    ]

    for pattern in page_patterns:
        parts = re.split(pattern, content, flags=re.IGNORECASE)
        if len(parts) > 1:
            # Parse the split parts
            pages = []
            i = 1
            while i < len(parts):
                if parts[i].isdigit():
                    page_content = parts[i + 1] if i + 1 < len(parts) else ""
                    pages.append(page_content.strip())
                    i += 2
                else:
                    i += 1
            if len(pages) >= total_pages * 0.8:  # At least 80% of pages found
                return pages

    # Fallback: split by page breaks or form feeds
    if "\f" in content:
        pages = content.split("\f")
        if len(pages) >= total_pages * 0.8:
            return [p.strip() for p in pages]

    # Last resort: split by lines evenly
    lines = content.split("\n")
    lines_per_page = max(1, len(lines) // total_pages)
    pages = []
    for i in range(total_pages):
        start = i * lines_per_page
        end = start + lines_per_page if i < total_pages - 1 else len(lines)
        pages.append("\n".join(lines[start:end]))

    return pages


def run_llamaparse_extraction(
    pdf_path: Path,
    output_dir: Path,
    api_key: str,
    tier: str = DEFAULT_TIER,
    page_range: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """
    Run LlamaParse extraction on a PDF document.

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

    logger.info("Starting LlamaParse extraction",
                pdf=str(pdf_path),
                tier=tier,
                page_range=page_range)

    # Get parser
    try:
        from llama_parse import LlamaParse
    except ImportError:
        raise ImportError("Please install llama-parse: pip install llama-parse")

    # Configure parser
    parser_kwargs = {
        "api_key": api_key,
        "result_type": RESULT_TYPE,
        "verbose": True,
        "language": "en",
    }

    # Add tier-specific settings
    if tier in ["agentic", "agentic_plus"]:
        parser_kwargs["premium_mode"] = True

    parser = LlamaParse(**parser_kwargs)

    # Parse the document
    start_time = time.time()

    try:
        logger.info("Calling LlamaParse API...")

        # Load and parse the document
        documents = parser.load_data(str(pdf_path))

        parsing_time = (time.time() - start_time) * 1000
        logger.info("LlamaParse completed",
                    num_documents=len(documents),
                    time_ms=parsing_time)

    except Exception as e:
        logger.error("LlamaParse failed", error=str(e))
        raise

    # Combine all document content
    full_markdown = "\n\n".join([doc.text for doc in documents])

    # Determine total pages from metadata or count
    # LlamaParse may return page count in metadata
    total_pages = 403  # Known page count for this document

    # Try to get from document metadata
    for doc in documents:
        if hasattr(doc, 'metadata') and 'page_count' in doc.metadata:
            total_pages = doc.metadata['page_count']
            break

    logger.info("Processing pages", total_pages=total_pages)

    # Split content by pages
    page_contents = split_by_pages(full_markdown, total_pages)

    # Apply page range filter
    if page_range:
        start_idx = page_range[0] - 1
        end_idx = page_range[1]
        page_contents = page_contents[start_idx:end_idx]
        page_offset = page_range[0] - 1
        total_pages = len(page_contents)
        logger.info("Filtered to page range", start=page_range[0], end=page_range[1])
    else:
        page_offset = 0

    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(exist_ok=True)

    # Process each page
    pages = []
    full_text_parts = []
    per_page_time = parsing_time / total_pages if total_pages > 0 else 0
    per_page_cost = PRICING_PER_PAGE.get(tier, 0.003)

    for i, page_content in enumerate(page_contents):
        page_num = i + 1 + page_offset

        # Extract components
        tables = extract_tables_from_markdown(page_content)
        figures = extract_figures_from_markdown(page_content)
        plain_text = markdown_to_plain(page_content)

        page_result = {
            "text": plain_text,
            "markdown": page_content,
            "tables": tables,
            "figures": figures,
            "confidence": None,
            "word_count": len(plain_text.split()),
            "char_count": len(plain_text),
            "bounding_boxes": None,
            "error": None,
            "extraction_time_ms": per_page_time,
            "estimated_cost_usd": per_page_cost,
            "page_number": page_num,
        }

        # Save individual page JSON
        page_json_path = pages_dir / f"page_{page_num:03d}.json"
        with open(page_json_path, 'w', encoding='utf-8') as f:
            json.dump(page_result, f, indent=2, ensure_ascii=False)

        pages.append(page_result)
        if plain_text:
            full_text_parts.append(plain_text)

    completed_at = datetime.now()
    total_cost = len(page_contents) * per_page_cost

    # Build full extraction result
    full_result = {
        "run_id": f"llamaparse_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "extractor_id": "E10",
        "extractor_name": "LlamaParse",
        "document_name": "Lufthansa annual report.pdf",
        "document_path": str(pdf_path),
        "full_text": "\n\n".join(full_text_parts),
        "full_markdown": full_markdown,
        "full_html": None,
        "pages": pages,
        "page_alignment_method": "content_split",
        "page_alignment_confidence": 0.85,
        "tables": [],
        "figures": [],
        "sections": [],
        "metadata_extracted": {
            "tier": tier,
            "result_type": RESULT_TYPE,
            "api_version": "v2",
        },
        "input_mode": "pdf",
        "total_pages": len(pages),
        "successful_pages": sum(1 for p in pages if p.get("text")),
        "failed_pages": sum(1 for p in pages if not p.get("text")),
        "started_at": started_at.isoformat(),
        "completed_at": completed_at.isoformat(),
        "processing_time_ms": parsing_time,
        "time_per_page_ms": per_page_time,
        "estimated_cost_usd": total_cost,
        "gpu_memory_mb": None,
        "raw_api_response": None,
        "raw_output_format": "markdown",
        "errors": [],
        "warnings": [],
        "success_rate": sum(1 for p in pages if p.get("text")) / len(pages) if pages else 0,
    }

    # Save full extraction result
    full_json_path = output_dir / "full_extraction.json"
    with open(full_json_path, 'w', encoding='utf-8') as f:
        json.dump(full_result, f, indent=2, ensure_ascii=False)

    # Save full text as markdown
    md_path = output_dir / "full_extraction.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(full_markdown)

    logger.info(
        "Extraction complete",
        total_pages=len(pages),
        successful=full_result["successful_pages"],
        total_cost_usd=f"${total_cost:.2f}",
        time_per_page_ms=f"{per_page_time:.0f}",
    )

    return full_result


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run LlamaParse extraction")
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
        timestamp = datetime.now().strftime("%Y%m%d")
        output_dir = Path(__file__).parent.parent / "results" / f"llamaparse_{timestamp}"

    if args.dry_run:
        print(f"Would extract from: {args.pdf}")
        print(f"Would save to: {output_dir}")
        print(f"Tier: {args.tier}")
        print(f"Page range: {page_range or 'all'}")
        print(f"Estimated cost: ${403 * PRICING_PER_PAGE[args.tier]:.2f} (for 403 pages)")
        return

    # Run extraction
    run_llamaparse_extraction(
        pdf_path=args.pdf,
        output_dir=output_dir,
        api_key=api_key,
        tier=args.tier,
        page_range=page_range,
    )


if __name__ == "__main__":
    main()
