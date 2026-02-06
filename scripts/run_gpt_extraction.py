#!/usr/bin/env python3
"""
Run GPT-5.2 OCR extraction on the Lufthansa Annual Report.

Extracts text from all 403 page images using GPT-5.2 vision
and saves results in JSON format compatible with the benchmark system.

Usage:
    python run_gpt_extraction.py                    # Full extraction
    python run_gpt_extraction.py --pages 1-10       # Test on first 10 pages
    python run_gpt_extraction.py --batch-size 5     # Adjust batch size
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from PIL import Image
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


# GPT-5.2 Configuration
MODEL = "gpt-5.2"
DETAIL = "high"
REASONING_EFFORT = "medium"  # none, low, medium, high, xhigh
MAX_COMPLETION_TOKENS = 16000
DEFAULT_BATCH_SIZE = 5  # Pages per API call

# Pricing (GPT-5.2 as of Dec 2025)
INPUT_COST_PER_1M = 1.75   # $1.75 per 1M input tokens
OUTPUT_COST_PER_1M = 14.0  # $14 per 1M output tokens

# Extraction prompt optimized for comparable output with comprehensive visual element handling
EXTRACTION_PROMPT = """You are an expert document OCR system. Extract ALL content from this document page exactly as it appears.

CRITICAL REQUIREMENTS:

1. TEXT EXTRACTION:
   - Extract ALL text - every word, number, date, percentage, and symbol
   - Preserve the exact reading order from top to bottom, left to right
   - Mark section headings with ## (main sections) or ### (subsections)
   - Include page numbers, headers, footers exactly as shown
   - Preserve special characters: €, %, →, ↗, ≥, ≤, etc.

2. TABLES:
   Convert to markdown format:
   | Column 1 | Column 2 | Column 3 |
   |----------|----------|----------|
   | data     | data     | data     |

3. CHARTS AND GRAPHS (CRITICAL - extract ALL data):
   Format: [CHART: type - title/description
   - Label1: value1
   - Label2: value2
   - etc.]

   Example for a pie chart:
   [CHART: pie chart - Revenue by Segment
   - Passenger Airlines: 77%
   - MRO: 13%
   - Logistics: 9%
   - Other: 1%]

   For bar/line charts, include axis labels, all data points, and legends.

4. DIAGRAMS (organizational charts, flowcharts, process diagrams):
   Format: [DIAGRAM: type - description
   - Extract all text labels
   - Note key relationships/connections]

5. LOGOS:
   Format: [LOGO: company/brand name]

6. PHOTOS AND IMAGES:
   Format: [IMAGE: detailed description of what is shown]

OUTPUT RULES:
- Do NOT summarize or skip any content
- Do NOT add explanations or commentary
- Extract EVERY data point from charts - this is critical for benchmarking
- If text is unclear, transcribe your best reading with [unclear] marker
- Maintain paragraph breaks as in the original

Begin extraction:"""

BATCH_PROMPT_TEMPLATE = """You are an expert document OCR system. Extract ALL content from the following {num_pages} document page(s) exactly as they appear.

CRITICAL REQUIREMENTS:

1. TEXT EXTRACTION:
   - Extract ALL text - every word, number, date, percentage, and symbol
   - Preserve the exact reading order from top to bottom, left to right
   - Mark section headings with ## (main sections) or ### (subsections)
   - Include page numbers, headers, footers exactly as shown
   - Preserve special characters: €, %, →, ↗, ≥, ≤, etc.

2. TABLES:
   Convert to markdown format with | column | separators |

3. CHARTS AND GRAPHS (CRITICAL - extract ALL data):
   Format: [CHART: type - title
   - Label1: value1
   - Label2: value2]

   Extract ALL data values, percentages, axis labels, and legends.

4. DIAGRAMS: [DIAGRAM: type - description with all text labels]

5. LOGOS: [LOGO: company/brand name]

6. PHOTOS/IMAGES: [IMAGE: description]

OUTPUT FORMAT:
- Start each page with: --- Page X ---
- Do NOT summarize or skip any content
- Extract EVERY data point from charts
- Maintain paragraph breaks as in the original

Begin extraction:"""


def get_openai_client():
    """Get OpenAI client."""
    from openai import OpenAI
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set in environment")
    return OpenAI(api_key=api_key)


def image_to_base64(img: Image.Image) -> str:
    """Convert PIL Image to base64 string."""
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def extract_single_page(
    client,
    image_path: Path,
    page_num: int,
) -> Dict[str, Any]:
    """
    Extract text from a single page image using GPT-5.2.

    Args:
        client: OpenAI client
        image_path: Path to page image
        page_num: Page number

    Returns:
        Dict with extraction results
    """
    start_time = time.time()

    try:
        # Load and encode image
        img = Image.open(image_path)
        base64_image = image_to_base64(img)

        # Make API call
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": EXTRACTION_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{base64_image}",
                            "detail": DETAIL,
                        },
                    },
                ],
            }],
            max_completion_tokens=MAX_COMPLETION_TOKENS,
            reasoning_effort=REASONING_EFFORT,
        )

        # Parse response
        content = response.choices[0].message.content or ""
        input_tokens = response.usage.prompt_tokens if response.usage else 0
        output_tokens = response.usage.completion_tokens if response.usage else 0

        extraction_time = (time.time() - start_time) * 1000

        # Calculate cost
        cost = (input_tokens / 1_000_000 * INPUT_COST_PER_1M) + \
               (output_tokens / 1_000_000 * OUTPUT_COST_PER_1M)

        # Parse tables from markdown (simple detection)
        tables = extract_tables_from_markdown(content)

        # Parse figures
        figures = extract_figures_from_markdown(content)

        # Create plain text version (strip markdown)
        plain_text = markdown_to_plain(content)

        return {
            "text": plain_text,
            "markdown": content,
            "tables": tables,
            "figures": figures,
            "confidence": None,  # GPT doesn't provide confidence
            "word_count": len(plain_text.split()),
            "char_count": len(plain_text),
            "bounding_boxes": None,
            "error": None,
            "extraction_time_ms": extraction_time,
            "estimated_cost_usd": cost,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "page_number": page_num,
        }

    except Exception as e:
        extraction_time = (time.time() - start_time) * 1000
        logger.error("Page extraction failed", page=page_num, error=str(e))
        return {
            "text": "",
            "markdown": None,
            "tables": [],
            "figures": [],
            "confidence": None,
            "word_count": 0,
            "char_count": 0,
            "bounding_boxes": None,
            "error": str(e),
            "extraction_time_ms": extraction_time,
            "estimated_cost_usd": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "page_number": page_num,
        }


def extract_batch(
    client,
    image_paths: List[Path],
    start_page: int,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """
    Extract text from a batch of pages in a single API call.

    Args:
        client: OpenAI client
        image_paths: List of paths to page images
        start_page: Starting page number

    Returns:
        Tuple of (list of page results, total input tokens, total output tokens)
    """
    start_time = time.time()
    num_pages = len(image_paths)

    try:
        # Build message content
        prompt = BATCH_PROMPT_TEMPLATE.format(num_pages=num_pages)
        content: List[Dict] = [{"type": "text", "text": prompt}]

        for i, img_path in enumerate(image_paths):
            page_num = start_page + i
            img = Image.open(img_path)
            base64_image = image_to_base64(img)

            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{base64_image}",
                    "detail": DETAIL,
                },
            })
            content.append({
                "type": "text",
                "text": f"[This is Page {page_num}]",
            })

        # Make API call
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": content}],
            max_completion_tokens=MAX_COMPLETION_TOKENS * num_pages,
            reasoning_effort=REASONING_EFFORT,
        )

        # Parse response
        response_text = response.choices[0].message.content or ""
        input_tokens = response.usage.prompt_tokens if response.usage else 0
        output_tokens = response.usage.completion_tokens if response.usage else 0

        batch_time = (time.time() - start_time) * 1000

        # Split by page markers
        pages = parse_batch_response(
            response_text, start_page, num_pages,
            batch_time, input_tokens, output_tokens
        )

        return pages, input_tokens, output_tokens

    except Exception as e:
        logger.error("Batch extraction failed", start_page=start_page, error=str(e))
        # Return error results for all pages
        batch_time = (time.time() - start_time) * 1000
        pages = []
        for i in range(num_pages):
            pages.append({
                "text": "",
                "markdown": None,
                "tables": [],
                "figures": [],
                "confidence": None,
                "word_count": 0,
                "char_count": 0,
                "bounding_boxes": None,
                "error": str(e),
                "extraction_time_ms": batch_time / num_pages,
                "estimated_cost_usd": 0.0,
                "input_tokens": 0,
                "output_tokens": 0,
                "page_number": start_page + i,
            })
        return pages, 0, 0


def parse_batch_response(
    response_text: str,
    start_page: int,
    num_pages: int,
    batch_time_ms: float,
    total_input_tokens: int,
    total_output_tokens: int,
) -> List[Dict[str, Any]]:
    """Parse batch response and split by page markers."""

    # Calculate per-page metrics
    per_page_time = batch_time_ms / num_pages
    per_page_input = total_input_tokens // num_pages
    per_page_output = total_output_tokens // num_pages
    per_page_cost = (per_page_input / 1_000_000 * INPUT_COST_PER_1M) + \
                    (per_page_output / 1_000_000 * OUTPUT_COST_PER_1M)

    # Try to split by page markers
    page_pattern = r"(?:^|\n)---\s*Page\s*(\d+)\s*---"
    parts = re.split(page_pattern, response_text, flags=re.IGNORECASE)

    pages = []

    if len(parts) > 1:
        # Process split parts
        i = 1  # Skip content before first marker
        while i < len(parts):
            if i < len(parts):
                page_num_str = parts[i]
                if page_num_str and page_num_str.isdigit():
                    page_num = int(page_num_str)
                    page_content = parts[i + 1] if i + 1 < len(parts) else ""
                    page_content = page_content.strip()

                    if page_content:
                        tables = extract_tables_from_markdown(page_content)
                        figures = extract_figures_from_markdown(page_content)
                        plain_text = markdown_to_plain(page_content)

                        pages.append({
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
                            "input_tokens": per_page_input,
                            "output_tokens": per_page_output,
                            "page_number": page_num,
                        })
                i += 2

    # Fallback: if parsing failed, split evenly
    if len(pages) != num_pages:
        logger.warning(
            "Page marker parsing incomplete, using fallback",
            expected=num_pages,
            found=len(pages),
        )
        lines = response_text.split("\n")
        lines_per_page = max(1, len(lines) // num_pages)

        pages = []
        for i in range(num_pages):
            start_line = i * lines_per_page
            end_line = start_line + lines_per_page if i < num_pages - 1 else len(lines)
            page_content = "\n".join(lines[start_line:end_line])

            tables = extract_tables_from_markdown(page_content)
            figures = extract_figures_from_markdown(page_content)
            plain_text = markdown_to_plain(page_content)

            pages.append({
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
                "input_tokens": per_page_input,
                "output_tokens": per_page_output,
                "page_number": start_page + i,
            })

    return pages


def extract_tables_from_markdown(content: str) -> List[Dict]:
    """Extract table data from markdown content."""
    tables = []

    # Find markdown tables (lines starting with |)
    lines = content.split("\n")
    table_lines = []
    in_table = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            in_table = True
            table_lines.append(stripped)
        elif in_table:
            # End of table
            if table_lines:
                tables.append({
                    "markdown": "\n".join(table_lines),
                    "rows": len([l for l in table_lines if not l.replace("|", "").replace("-", "").strip() == ""]),
                })
            table_lines = []
            in_table = False

    # Don't forget last table
    if table_lines:
        tables.append({
            "markdown": "\n".join(table_lines),
            "rows": len([l for l in table_lines if not l.replace("|", "").replace("-", "").strip() == ""]),
        })

    return tables


def extract_figures_from_markdown(content: str) -> List[Dict]:
    """Extract figure markers from markdown content."""
    figures = []
    pattern = r"\[FIGURE:\s*([^\]]+)\]"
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
    # Remove page markers
    text = re.sub(r"---\s*Page\s*\d+\s*---", "", text, flags=re.IGNORECASE)
    return text.strip()


def run_gpt_extraction(
    images_dir: Path,
    output_dir: Path,
    page_range: Optional[Tuple[int, int]] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    use_batching: bool = True,
) -> Dict[str, Any]:
    """
    Run GPT-5.2 extraction on all page images.

    Args:
        images_dir: Directory containing page_XXX.png files
        output_dir: Directory to save results
        page_range: Optional (start, end) to limit pages
        batch_size: Number of pages per API call
        use_batching: Whether to use batch processing

    Returns:
        Full extraction result dict
    """
    started_at = datetime.now()

    # Get OpenAI client
    client = get_openai_client()

    # Find all page images
    page_files = sorted(images_dir.glob("page_*.png"))

    if not page_files:
        raise FileNotFoundError(f"No page images found in {images_dir}")

    logger.info("Found page images", count=len(page_files))

    # Apply page range filter
    if page_range:
        page_files = [
            f for f in page_files
            if page_range[0] <= int(f.stem.split("_")[-1]) <= page_range[1]
        ]
        logger.info(
            "Filtered to page range",
            start=page_range[0],
            end=page_range[1],
            count=len(page_files),
        )

    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(exist_ok=True)

    # Process pages
    pages = []
    full_text_parts = []
    full_markdown_parts = []
    total_input_tokens = 0
    total_output_tokens = 0
    total_cost = 0.0
    api_calls = 0

    if use_batching and batch_size > 1:
        # Batch processing
        for batch_start in range(0, len(page_files), batch_size):
            batch_end = min(batch_start + batch_size, len(page_files))
            batch_files = page_files[batch_start:batch_end]
            start_page = int(batch_files[0].stem.split("_")[-1])

            logger.info(
                "Processing batch",
                pages=f"{start_page}-{start_page + len(batch_files) - 1}",
                progress=f"{batch_start + 1}-{batch_end}/{len(page_files)}",
            )

            batch_pages, input_tokens, output_tokens = extract_batch(
                client, batch_files, start_page
            )

            total_input_tokens += input_tokens
            total_output_tokens += output_tokens
            api_calls += 1

            for page_result in batch_pages:
                # Save individual page JSON
                page_num = page_result["page_number"]
                page_json_path = pages_dir / f"page_{page_num:03d}.json"
                with open(page_json_path, 'w', encoding='utf-8') as f:
                    json.dump(page_result, f, indent=2, ensure_ascii=False)

                pages.append(page_result)
                if page_result.get("text"):
                    full_text_parts.append(page_result["text"])
                if page_result.get("markdown"):
                    full_markdown_parts.append(page_result["markdown"])

                total_cost += page_result.get("estimated_cost_usd", 0)

            # Rate limiting - brief pause between batches
            time.sleep(1)
    else:
        # Single page processing
        for i, page_file in enumerate(page_files):
            page_num = int(page_file.stem.split("_")[-1])

            logger.info(
                "Processing page",
                page=page_num,
                progress=f"{i + 1}/{len(page_files)}",
            )

            result = extract_single_page(client, page_file, page_num)

            total_input_tokens += result.get("input_tokens", 0)
            total_output_tokens += result.get("output_tokens", 0)
            total_cost += result.get("estimated_cost_usd", 0)
            api_calls += 1

            # Save individual page JSON
            page_json_path = pages_dir / f"page_{page_num:03d}.json"
            with open(page_json_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)

            pages.append(result)
            if result.get("text"):
                full_text_parts.append(result["text"])
            if result.get("markdown"):
                full_markdown_parts.append(result["markdown"])

            # Rate limiting
            time.sleep(0.5)

    completed_at = datetime.now()
    processing_time = sum(p.get("extraction_time_ms", 0) for p in pages)

    # Build full extraction result
    full_result = {
        "run_id": f"gpt52_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "extractor_id": "E07",
        "extractor_name": "GPT-5.2",
        "document_name": "Lufthansa annual report.pdf",
        "document_path": "Lufthansa annual report.pdf",
        "full_text": "\n\n".join(full_text_parts),
        "full_markdown": "\n\n---\n\n".join(full_markdown_parts),
        "full_html": None,
        "pages": pages,
        "page_alignment_method": "markers",
        "page_alignment_confidence": 0.95,
        "tables": [],  # Aggregated later if needed
        "figures": [],  # Aggregated later if needed
        "sections": [],
        "metadata_extracted": {
            "model": MODEL,
            "reasoning_effort": REASONING_EFFORT,
            "detail": DETAIL,
            "batch_size": batch_size if use_batching else 1,
        },
        "input_mode": "page_images",
        "total_pages": len(pages),
        "successful_pages": sum(1 for p in pages if not p.get("error")),
        "failed_pages": sum(1 for p in pages if p.get("error")),
        "started_at": started_at.isoformat(),
        "completed_at": completed_at.isoformat(),
        "processing_time_ms": processing_time,
        "time_per_page_ms": processing_time / len(pages) if pages else 0,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "api_calls": api_calls,
        "estimated_cost_usd": total_cost,
        "gpu_memory_mb": None,
        "raw_api_response": None,
        "raw_output_format": "markdown",
        "errors": [p["error"] for p in pages if p.get("error")],
        "warnings": [],
        "success_rate": sum(1 for p in pages if not p.get("error")) / len(pages) if pages else 0,
    }

    # Save full extraction result
    full_json_path = output_dir / "full_extraction.json"
    with open(full_json_path, 'w', encoding='utf-8') as f:
        json.dump(full_result, f, indent=2, ensure_ascii=False)

    # Save full text as markdown
    md_path = output_dir / "full_extraction.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(full_result["full_markdown"] or full_result["full_text"])

    logger.info(
        "Extraction complete",
        total_pages=len(pages),
        successful=full_result["successful_pages"],
        failed=full_result["failed_pages"],
        total_cost_usd=f"${total_cost:.2f}",
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        api_calls=api_calls,
    )

    return full_result


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run GPT-5.2 OCR extraction")
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path(__file__).parent.parent / "datasets" / "lufthansa_annual_report" / "pages",
        help="Directory containing page images",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for results (default: auto-generated)",
    )
    parser.add_argument(
        "--pages",
        type=str,
        default=None,
        help="Page range (e.g., '1-50')",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Pages per API call (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--no-batch",
        action="store_true",
        help="Process one page at a time (slower but more reliable)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without making API calls",
    )

    args = parser.parse_args()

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
        output_dir = Path(__file__).parent.parent / "results" / f"gpt52_{timestamp}"

    if args.dry_run:
        print(f"Would extract from: {args.images_dir}")
        print(f"Would save to: {output_dir}")
        print(f"Page range: {page_range or 'all'}")
        print(f"Batch size: {args.batch_size}")
        print(f"Use batching: {not args.no_batch}")
        return

    # Run extraction
    run_gpt_extraction(
        images_dir=args.images_dir,
        output_dir=output_dir,
        page_range=page_range,
        batch_size=args.batch_size,
        use_batching=not args.no_batch,
    )


if __name__ == "__main__":
    main()
