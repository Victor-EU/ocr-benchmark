#!/usr/bin/env python3
"""
Run Gemini OCR extraction on the Lufthansa Annual Report.

Supports multiple Gemini models:
- gemini-2.5-flash (E08) - Latest Flash model
- gemini-3-flash-preview (E11) - Next-gen Flash
- gemini-3-pro-preview (E09) - Next-gen Pro

Usage:
    python run_gemini_extraction.py --model gemini-2.5-flash
    python run_gemini_extraction.py --model gemini-3-pro-preview --pages 1-10
    python run_gemini_extraction.py --model gemini-2.5-flash --batch-size 10
"""

from __future__ import annotations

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


# =============================================================================
# Model Configurations
# =============================================================================

GEMINI_MODELS = {
    # Gemini 2.5 Flash (E08)
    "gemini-2.5-flash": {
        "extractor_id": "E08",
        "extractor_name": "Gemini 2.5 Flash",
        "max_images_per_request": 50,
        "max_output_tokens": 65536,
        "default_batch_size": 20,
        "input_cost_per_1m": 0.15,    # $0.15 per 1M input tokens (estimate)
        "output_cost_per_1m": 0.60,   # $0.60 per 1M output tokens (estimate)
    },
    # Gemini 3 Flash Preview (E11)
    # Note: batch_size reduced to 5 to avoid RECITATION filter with larger batches
    "gemini-3-flash-preview": {
        "extractor_id": "E11",
        "extractor_name": "Gemini 3 Flash Preview",
        "max_images_per_request": 50,
        "max_output_tokens": 65536,
        "default_batch_size": 5,
        "input_cost_per_1m": 0.20,    # Estimate for preview
        "output_cost_per_1m": 0.80,   # Estimate for preview
    },
    # Gemini 3 Pro Preview (E09)
    "gemini-3-pro-preview": {
        "extractor_id": "E09",
        "extractor_name": "Gemini 3 Pro Preview",
        "max_images_per_request": 50,
        "max_output_tokens": 65536,
        "default_batch_size": 10,
        "input_cost_per_1m": 1.25,    # Estimate for Pro
        "output_cost_per_1m": 5.00,   # Estimate for Pro
    },
}

# Default DPI for page images
DEFAULT_DPI = 150


# =============================================================================
# Unified Extraction Prompt (same as GPT-5.2)
# =============================================================================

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


# =============================================================================
# Helper Functions
# =============================================================================

def get_gemini_client():
    """Get Gemini client."""
    from google import genai
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not set in environment")
    return genai.Client(api_key=api_key)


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
    """Extract figure/chart/image markers from content."""
    figures = []

    # Charts
    chart_pattern = r"\[CHART:\s*([^\]]+)\]"
    for match in re.findall(chart_pattern, content, re.IGNORECASE | re.DOTALL):
        figures.append({"type": "chart", "description": match.strip()})

    # Diagrams
    diagram_pattern = r"\[DIAGRAM:\s*([^\]]+)\]"
    for match in re.findall(diagram_pattern, content, re.IGNORECASE | re.DOTALL):
        figures.append({"type": "diagram", "description": match.strip()})

    # Images
    image_pattern = r"\[IMAGE:\s*([^\]]+)\]"
    for match in re.findall(image_pattern, content, re.IGNORECASE | re.DOTALL):
        figures.append({"type": "image", "description": match.strip()})

    # Logos
    logo_pattern = r"\[LOGO:\s*([^\]]+)\]"
    for match in re.findall(logo_pattern, content, re.IGNORECASE | re.DOTALL):
        figures.append({"type": "logo", "description": match.strip()})

    return figures


def markdown_to_plain(markdown: str) -> str:
    """Convert markdown to plain text."""
    text = markdown
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"---\s*Page\s*\d+\s*---", "", text, flags=re.IGNORECASE)
    return text.strip()


def calculate_cost(input_tokens: int, output_tokens: int, model_config: dict) -> float:
    """Calculate cost in USD."""
    return (
        (input_tokens / 1_000_000 * model_config["input_cost_per_1m"]) +
        (output_tokens / 1_000_000 * model_config["output_cost_per_1m"])
    )


# =============================================================================
# Extraction Functions
# =============================================================================

def extract_batch(
    client,
    model: str,
    model_config: dict,
    image_paths: List[Path],
    start_page: int,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """
    Extract text from a batch of pages in a single API call.

    Returns:
        Tuple of (list of page results, total input tokens, total output tokens)
    """
    from google.genai import types

    start_time = time.time()
    num_pages = len(image_paths)

    try:
        # Build content parts
        prompt = BATCH_PROMPT_TEMPLATE.format(num_pages=num_pages)
        parts = [types.Part.from_text(text=prompt)]

        for i, img_path in enumerate(image_paths):
            page_num = start_page + i

            # Load and convert image
            img = Image.open(img_path)
            buffer = BytesIO()
            img.save(buffer, format="PNG")
            image_bytes = buffer.getvalue()

            parts.append(types.Part.from_bytes(
                data=image_bytes,
                mime_type="image/png",
            ))
            parts.append(types.Part.from_text(text=f"[This is Page {page_num}]"))

        # Make API call
        response = client.models.generate_content(
            model=model,
            contents=[types.Content(parts=parts)],
            config=types.GenerateContentConfig(
                temperature=0,
                max_output_tokens=model_config["max_output_tokens"],
            ),
        )

        batch_time = (time.time() - start_time) * 1000

        # Parse response
        response_text = response.text or ""
        input_tokens = 0
        output_tokens = 0

        if hasattr(response, "usage_metadata") and response.usage_metadata:
            input_tokens = response.usage_metadata.prompt_token_count or 0
            output_tokens = response.usage_metadata.candidates_token_count or 0

        # Parse into pages
        pages = parse_batch_response(
            response_text, start_page, num_pages,
            batch_time, input_tokens, output_tokens, model_config
        )

        return pages, input_tokens, output_tokens

    except Exception as e:
        logger.error("Batch extraction failed", start_page=start_page, error=str(e))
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
    model_config: dict,
) -> List[Dict[str, Any]]:
    """Parse batch response and split by page markers."""

    per_page_time = batch_time_ms / num_pages
    per_page_input = total_input_tokens // num_pages
    per_page_output = total_output_tokens // num_pages
    per_page_cost = calculate_cost(per_page_input, per_page_output, model_config)

    # Try to split by page markers
    page_pattern = r"(?:^|\n)---\s*Page\s*(\d+)\s*---"
    parts = re.split(page_pattern, response_text, flags=re.IGNORECASE)

    pages = []

    if len(parts) > 1:
        i = 1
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

    # Fallback: split evenly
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


def run_gemini_extraction(
    model: str,
    images_dir: Path,
    output_dir: Path,
    page_range: Optional[Tuple[int, int]] = None,
    batch_size: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run Gemini extraction on all page images.

    Args:
        model: Gemini model name
        images_dir: Directory containing page_XXX.png files
        output_dir: Directory to save results
        page_range: Optional (start, end) to limit pages
        batch_size: Override default batch size

    Returns:
        Full extraction result dict
    """
    started_at = datetime.now()

    # Validate model
    if model not in GEMINI_MODELS:
        raise ValueError(f"Unknown model: {model}. Available: {list(GEMINI_MODELS.keys())}")

    model_config = GEMINI_MODELS[model]
    batch_size = batch_size or model_config["default_batch_size"]

    logger.info(
        "Starting Gemini extraction",
        model=model,
        extractor_id=model_config["extractor_id"],
        batch_size=batch_size,
    )

    # Get client
    client = get_gemini_client()

    # Find page images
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
            client, model, model_config, batch_files, start_page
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

        # Rate limiting pause
        time.sleep(1)

    completed_at = datetime.now()
    processing_time = sum(p.get("extraction_time_ms", 0) for p in pages)

    # Build full result
    full_result = {
        "run_id": f"{model_config['extractor_id']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "extractor_id": model_config["extractor_id"],
        "extractor_name": model_config["extractor_name"],
        "document_name": "Lufthansa annual report.pdf",
        "document_path": "Lufthansa annual report.pdf",
        "full_text": "\n\n".join(full_text_parts),
        "full_markdown": "\n\n---\n\n".join(full_markdown_parts),
        "full_html": None,
        "pages": pages,
        "page_alignment_method": "markers",
        "page_alignment_confidence": 0.95,
        "tables": [],
        "figures": [],
        "sections": [],
        "metadata_extracted": {
            "model": model,
            "batch_size": batch_size,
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

    # Save results
    full_json_path = output_dir / "full_extraction.json"
    with open(full_json_path, 'w', encoding='utf-8') as f:
        json.dump(full_result, f, indent=2, ensure_ascii=False)

    md_path = output_dir / "full_extraction.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(full_result["full_markdown"] or full_result["full_text"])

    logger.info(
        "Extraction complete",
        model=model,
        total_pages=len(pages),
        successful=full_result["successful_pages"],
        failed=full_result["failed_pages"],
        total_cost_usd=f"${total_cost:.2f}",
        api_calls=api_calls,
    )

    return full_result


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Run Gemini OCR extraction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Available models:
  gemini-2.5-flash       Latest Flash model (E08)
  gemini-3-flash-preview Next-gen Flash preview (E11)
  gemini-3-pro-preview   Next-gen Pro preview (E09)

Examples:
  python run_gemini_extraction.py --model gemini-2.5-flash
  python run_gemini_extraction.py --model gemini-3-pro-preview --pages 1-50
        """,
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(GEMINI_MODELS.keys()),
        help="Gemini model to use",
    )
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
        help="Output directory (default: auto-generated)",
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
        default=None,
        help="Override default batch size",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without API calls",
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
        model_config = GEMINI_MODELS[args.model]
        timestamp = datetime.now().strftime("%Y%m%d")
        output_dir = Path(__file__).parent.parent / "results" / f"{model_config['extractor_id']}_{timestamp}"

    if args.dry_run:
        model_config = GEMINI_MODELS[args.model]
        print(f"Model: {args.model}")
        print(f"Extractor ID: {model_config['extractor_id']}")
        print(f"Extractor Name: {model_config['extractor_name']}")
        print(f"Output directory: {output_dir}")
        print(f"Page range: {page_range or 'all'}")
        print(f"Batch size: {args.batch_size or model_config['default_batch_size']}")
        return

    run_gemini_extraction(
        model=args.model,
        images_dir=args.images_dir,
        output_dir=output_dir,
        page_range=page_range,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
