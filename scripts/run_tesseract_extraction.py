#!/usr/bin/env python3
"""
Run Tesseract OCR extraction on the Lufthansa Annual Report.

Extracts text from all 403 page images using Tesseract OCR
and saves results in JSON format compatible with the benchmark system.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytesseract
from PIL import Image
import structlog

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ]
)
logger = structlog.get_logger()


def extract_page(image_path: Path, lang: str = "eng") -> Dict[str, Any]:
    """
    Extract text from a single page image using Tesseract.

    Args:
        image_path: Path to page image
        lang: Tesseract language code

    Returns:
        Dict with extraction results
    """
    start_time = time.time()

    try:
        # Load image
        img = Image.open(image_path)

        # Run OCR with default settings
        # OEM 3 = Default, PSM 3 = Fully automatic page segmentation
        custom_config = "--oem 3 --psm 3"

        text = pytesseract.image_to_string(img, lang=lang, config=custom_config)

        # Get confidence data
        data = pytesseract.image_to_data(
            img,
            lang=lang,
            config=custom_config,
            output_type=pytesseract.Output.DICT
        )

        # Calculate average confidence (excluding -1 values)
        confidences = [c for c in data["conf"] if c > 0]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

        # Count words
        words = [w for w in text.split() if w.strip()]
        word_count = len(words)

        extraction_time = (time.time() - start_time) * 1000

        return {
            "text": text,
            "markdown": None,  # Tesseract doesn't produce markdown
            "tables": [],  # Tesseract doesn't detect tables
            "figures": [],  # Tesseract doesn't detect figures
            "confidence": avg_confidence / 100.0,  # Normalize to 0-1
            "word_count": word_count,
            "char_count": len(text),
            "bounding_boxes": None,
            "error": None,
            "extraction_time_ms": extraction_time,
            "estimated_cost_usd": 0.0,  # Free/local
            "input_tokens": 0,
            "output_tokens": 0,
        }

    except Exception as e:
        extraction_time = (time.time() - start_time) * 1000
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
        }


def run_tesseract_extraction(
    images_dir: Path,
    output_dir: Path,
    lang: str = "eng",
    page_range: tuple = None,
) -> Dict[str, Any]:
    """
    Run Tesseract extraction on all page images.

    Args:
        images_dir: Directory containing page_XXX.png files
        output_dir: Directory to save results
        lang: Tesseract language code
        page_range: Optional (start, end) to limit pages

    Returns:
        Full extraction result dict
    """
    started_at = datetime.now()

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
        logger.info("Filtered to page range", start=page_range[0], end=page_range[1], count=len(page_files))

    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(exist_ok=True)

    # Process each page
    pages = []
    full_text_parts = []
    total_extraction_time = 0

    for i, page_file in enumerate(page_files):
        page_num = int(page_file.stem.split("_")[-1])

        logger.info("Processing page", page=page_num, progress=f"{i+1}/{len(page_files)}")

        # Extract
        result = extract_page(page_file, lang)
        result["page_number"] = page_num

        total_extraction_time += result["extraction_time_ms"]

        # Save individual page JSON
        page_json_path = pages_dir / f"page_{page_num:03d}.json"
        with open(page_json_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        pages.append(result)
        if result["text"]:
            full_text_parts.append(result["text"])

        # Log progress every 50 pages
        if (i + 1) % 50 == 0:
            avg_time = total_extraction_time / (i + 1)
            logger.info(
                "Progress update",
                completed=i + 1,
                total=len(page_files),
                avg_time_ms=f"{avg_time:.0f}",
            )

    completed_at = datetime.now()

    # Build full extraction result
    full_result = {
        "run_id": f"tesseract_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "extractor_id": "E02",
        "extractor_name": "Tesseract",
        "document_name": "Lufthansa annual report.pdf",
        "document_path": "Lufthansa annual report.pdf",
        "full_text": "\n\n".join(full_text_parts),
        "full_markdown": None,
        "full_html": None,
        "pages": pages,
        "page_alignment_method": "native",
        "page_alignment_confidence": 1.0,
        "tables": [],
        "figures": [],
        "sections": [],
        "metadata_extracted": {},
        "input_mode": "page_images",
        "total_pages": len(pages),
        "successful_pages": sum(1 for p in pages if not p.get("error")),
        "failed_pages": sum(1 for p in pages if p.get("error")),
        "started_at": started_at.isoformat(),
        "completed_at": completed_at.isoformat(),
        "processing_time_ms": total_extraction_time,
        "time_per_page_ms": total_extraction_time / len(pages) if pages else 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "api_calls": 0,
        "estimated_cost_usd": 0.0,
        "gpu_memory_mb": None,
        "raw_api_response": None,
        "raw_output_format": "text",
        "errors": [],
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
        f.write(full_result["full_text"])

    logger.info(
        "Extraction complete",
        total_pages=len(pages),
        successful=full_result["successful_pages"],
        failed=full_result["failed_pages"],
        total_time_ms=total_extraction_time,
        avg_time_per_page_ms=full_result["time_per_page_ms"],
    )

    return full_result


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run Tesseract OCR extraction")
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path(__file__).parent.parent / "datasets" / "lufthansa_annual_report" / "pages",
        help="Directory containing page images",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent.parent / "results" / "tesseract_extraction",
        help="Output directory for results",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="eng",
        help="Tesseract language code",
    )
    parser.add_argument(
        "--pages",
        type=str,
        default=None,
        help="Page range (e.g., '1-50')",
    )

    args = parser.parse_args()

    # Parse page range
    page_range = None
    if args.pages:
        parts = args.pages.split("-")
        page_range = (int(parts[0]), int(parts[1]))

    # Run extraction
    run_tesseract_extraction(
        images_dir=args.images_dir,
        output_dir=args.output_dir,
        lang=args.lang,
        page_range=page_range,
    )


if __name__ == "__main__":
    main()
