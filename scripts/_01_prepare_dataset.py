#!/usr/bin/env python3
"""Prepare dataset for OCR benchmark.

This script:
1. Converts PDF pages to images
2. Extracts reference text using PyMuPDF
3. Saves metadata
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.pdf_utils import (
    pdf_to_images,
    get_pdf_page_count,
    extract_pdf_metadata,
    extract_text_with_pymupdf,
)

import structlog

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer(),
    ]
)
logger = structlog.get_logger()


def prepare_dataset(
    pdf_path: Path,
    output_dir: Path,
    dpi: int = 300,
    page_range: Optional[Tuple[int, int]] = None,
) -> None:
    """
    Prepare dataset from PDF.

    Args:
        pdf_path: Path to source PDF
        output_dir: Output directory for dataset
        dpi: DPI for page images
        page_range: Optional (start, end) page range
    """
    logger.info("Preparing dataset", pdf=pdf_path.name, output_dir=str(output_dir))

    # Create directories
    output_dir.mkdir(parents=True, exist_ok=True)
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(exist_ok=True)
    reference_dir = output_dir / "reference"
    reference_dir.mkdir(exist_ok=True)

    # Copy or link source PDF
    full_pdf = output_dir / "full.pdf"
    if not full_pdf.exists():
        import shutil
        shutil.copy(pdf_path, full_pdf)
        logger.info("Copied source PDF", dest=str(full_pdf))

    # Extract metadata
    logger.info("Extracting metadata")
    metadata = extract_pdf_metadata(pdf_path)
    metadata["prepared_at"] = datetime.now().isoformat()
    metadata["source_path"] = str(pdf_path)
    metadata["dpi"] = dpi

    if page_range:
        metadata["page_range"] = {"start": page_range[0], "end": page_range[1]}

    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Metadata saved", pages=metadata["page_count"])

    # Convert to images
    logger.info("Converting pages to images", dpi=dpi)
    pdf_to_images(
        pdf_path,
        dpi=dpi,
        page_range=page_range,
        output_dir=pages_dir,
    )
    logger.info("Page images saved", dir=str(pages_dir))

    # Extract reference text
    logger.info("Extracting reference text with PyMuPDF")
    page_texts = extract_text_with_pymupdf(pdf_path)

    if isinstance(page_texts, str):
        page_texts = [page_texts]

    for i, text in enumerate(page_texts, 1):
        if page_range and (i < page_range[0] or i > page_range[1]):
            continue

        # Save plain text
        text_path = reference_dir / f"page_{i:03d}.txt"
        with open(text_path, "w", encoding="utf-8") as f:
            f.write(text)

        # Save JSON with metadata
        json_path = reference_dir / f"page_{i:03d}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({
                "page_number": i,
                "text": text,
                "char_count": len(text),
                "word_count": len(text.split()),
            }, f, indent=2, ensure_ascii=False)

    logger.info("Reference text saved", dir=str(reference_dir))
    logger.info("Dataset preparation complete")


def main():
    parser = argparse.ArgumentParser(description="Prepare OCR benchmark dataset")
    parser.add_argument(
        "--pdf",
        type=Path,
        required=True,
        help="Path to source PDF",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: datasets/<pdf_name>/)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI for page images (default: 300)",
    )
    parser.add_argument(
        "--start-page",
        type=int,
        default=None,
        help="Start page (1-indexed)",
    )
    parser.add_argument(
        "--end-page",
        type=int,
        default=None,
        help="End page (inclusive)",
    )

    args = parser.parse_args()

    # Resolve paths
    pdf_path = args.pdf.resolve()
    if not pdf_path.exists():
        logger.error("PDF not found", path=str(pdf_path))
        sys.exit(1)

    if args.output_dir:
        output_dir = args.output_dir.resolve()
    else:
        # Default: datasets/<pdf_stem>/
        base_dir = Path(__file__).parent.parent / "datasets"
        output_dir = base_dir / pdf_path.stem.replace(" ", "_").lower()

    # Page range
    page_range = None
    if args.start_page or args.end_page:
        start = args.start_page or 1
        end = args.end_page or get_pdf_page_count(pdf_path)
        page_range = (start, end)

    prepare_dataset(pdf_path, output_dir, args.dpi, page_range)


if __name__ == "__main__":
    main()
