#!/usr/bin/env python3
"""
Re-extract specific empty pages for Gemini models.
Processes pages one at a time to avoid RECITATION filter.
"""

import json
import os
import sys
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import List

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

# Model configurations
MODELS = {
    "gemini-2.5-flash": {
        "extractor_id": "E08",
        "output_dir": "E08_20260202",
        "input_cost_per_1m": 0.15,
        "output_cost_per_1m": 0.60,
    },
    "gemini-3-pro-preview": {
        "extractor_id": "E09",
        "output_dir": "E09_20260202",
        "input_cost_per_1m": 1.25,
        "output_cost_per_1m": 5.00,
    },
    "gemini-3-flash-preview": {
        "extractor_id": "E11",
        "output_dir": "E11_20260202",
        "input_cost_per_1m": 0.20,
        "output_cost_per_1m": 0.80,
    },
}

EXTRACTION_PROMPT = """You are an expert document OCR system. Extract ALL content from this document page exactly as it appears.

CRITICAL REQUIREMENTS:

1. TEXT EXTRACTION:
   - Extract ALL text - every word, number, date, percentage, and symbol
   - Preserve the exact reading order from top to bottom, left to right
   - Mark section headings with ## (main sections) or ### (subsections)
   - Include page numbers, headers, footers exactly as shown

2. TABLE EXTRACTION:
   - Convert ALL tables to proper markdown table format
   - Preserve exact column alignment and all cell values
   - Include table headers and all data rows
   - For financial tables: preserve exact number formatting

3. VISUAL ELEMENTS:
   - Mark charts with [CHART: brief description]
   - Mark diagrams with [DIAGRAM: brief description]
   - Mark logos with [LOGO: company/brand name]
   - Mark other images with [IMAGE: brief description]

4. STRUCTURE PRESERVATION:
   - Maintain paragraph breaks
   - Preserve bullet points and numbered lists
   - Keep footnotes and references

Output the extracted content in clean markdown format."""


def get_client():
    """Get Gemini client."""
    from google import genai
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not set")
    return genai.Client(api_key=api_key)


def extract_single_page(client, model: str, image_path: Path, page_num: int, model_config: dict) -> dict:
    """Extract a single page."""
    from google.genai import types

    start_time = time.time()

    try:
        # Load image
        img = Image.open(image_path)
        buffer = BytesIO()
        img.save(buffer, format="PNG")
        image_bytes = buffer.getvalue()

        # Build request
        parts = [
            types.Part.from_text(text=EXTRACTION_PROMPT),
            types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
        ]

        # Make API call
        response = client.models.generate_content(
            model=model,
            contents=[types.Content(parts=parts)],
            config=types.GenerateContentConfig(
                temperature=0,
                max_output_tokens=8192,
            ),
        )

        extraction_time = (time.time() - start_time) * 1000

        # Get response
        response_text = response.text or ""
        input_tokens = 0
        output_tokens = 0

        if hasattr(response, "usage_metadata") and response.usage_metadata:
            input_tokens = response.usage_metadata.prompt_token_count or 0
            output_tokens = response.usage_metadata.candidates_token_count or 0

        # Calculate cost
        cost = (input_tokens / 1_000_000 * model_config["input_cost_per_1m"] +
                output_tokens / 1_000_000 * model_config["output_cost_per_1m"])

        return {
            "page_number": page_num,
            "text": response_text,
            "markdown": response_text,
            "tables": [],
            "figures": [],
            "confidence": None,
            "word_count": len(response_text.split()),
            "char_count": len(response_text),
            "bounding_boxes": None,
            "error": None,
            "extraction_time_ms": extraction_time,
            "estimated_cost_usd": cost,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }

    except Exception as e:
        extraction_time = (time.time() - start_time) * 1000
        logger.error("Page extraction failed", page=page_num, error=str(e))
        return {
            "page_number": page_num,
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


def reextract_pages(model: str, pages: List[int], images_dir: Path, results_dir: Path):
    """Re-extract specific pages for a model."""
    if model not in MODELS:
        raise ValueError(f"Unknown model: {model}")

    model_config = MODELS[model]
    output_dir = results_dir / model_config["output_dir"] / "pages"

    logger.info(
        "Starting re-extraction",
        model=model,
        extractor_id=model_config["extractor_id"],
        pages_count=len(pages),
    )

    client = get_client()

    total_cost = 0.0
    successful = 0
    failed = 0

    for i, page_num in enumerate(pages):
        image_path = images_dir / f"page_{page_num:03d}.png"

        if not image_path.exists():
            logger.warning("Image not found", page=page_num, path=str(image_path))
            failed += 1
            continue

        logger.info(f"Extracting page {page_num} ({i+1}/{len(pages)})")

        result = extract_single_page(client, model, image_path, page_num, model_config)

        if result["text"]:
            # Save result
            output_path = output_dir / f"page_{page_num:03d}.json"
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)

            total_cost += result["estimated_cost_usd"]
            successful += 1
            logger.info(f"  -> {result['word_count']} words, ${result['estimated_cost_usd']:.4f}")
        else:
            failed += 1
            logger.warning(f"  -> Empty result: {result.get('error', 'unknown')}")

        # Rate limiting - small delay between requests
        time.sleep(0.5)

    logger.info(
        "Re-extraction complete",
        model=model,
        successful=successful,
        failed=failed,
        total_cost=f"${total_cost:.2f}",
    )

    return successful, failed, total_cost


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Re-extract empty pages for Gemini models")
    parser.add_argument("--model", required=True, choices=list(MODELS.keys()))
    parser.add_argument("--pages", required=True, help="Comma-separated list of page numbers")
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path(__file__).parent.parent / "data" / "images",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).parent.parent / "results",
    )

    args = parser.parse_args()

    # Parse pages
    pages = [int(p.strip()) for p in args.pages.split(",")]

    reextract_pages(
        model=args.model,
        pages=pages,
        images_dir=args.images_dir,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    main()
