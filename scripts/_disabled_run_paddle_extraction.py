#!/usr/bin/env python3
"""
PaddleOCR extraction with subprocess isolation for memory safety.

Each page is processed in a separate subprocess that terminates completely
after processing, ensuring memory is fully released between pages.

This prevents the common problem of memory accumulation that can
freeze the entire system.

Extractor ID: E10 (PaddleOCR)

Usage:
    python run_paddle_extraction.py                     # Full extraction
    python run_paddle_extraction.py --pages 1-10        # Test on first 10 pages
    python run_paddle_extraction.py --timeout 300       # Longer timeout
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()


# =============================================================================
# Configuration
# =============================================================================

EXTRACTOR_ID = "E10"
EXTRACTOR_NAME = "PaddleOCR"

# Default settings
DEFAULT_TIMEOUT = 300   # seconds per page (increased for CPU)
DEFAULT_MAX_IMAGE_DIM = 1920  # pixels - resize larger images


# =============================================================================
# Subprocess Worker Script
# =============================================================================

WORKER_SCRIPT = '''
import sys
import json
import time
import os
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')
os.environ['GLOG_minloglevel'] = '3'

def process_page(image_path, page_num):
    """Process a single page with PaddleOCR."""
    start_time = time.time()

    try:
        from paddleocr import PaddleOCR

        # Initialize with minimal params for v3.2.0
        # New API uses different parameter names
        ocr = PaddleOCR(
            lang='en',
            use_doc_orientation_classify=False,  # Disable to save memory
            use_doc_unwarping=False,  # Disable to save memory
            use_textline_orientation=True,
            text_det_limit_side_len=1920,
            text_det_limit_type='max',
        )

        # Run OCR - new API uses predict() but ocr() still works
        result = ocr.predict(image_path)

        # Extract text
        text_lines = []
        boxes = []
        confidences = []

        if result and len(result) > 0:
            # result is a dict with 'rec_texts', 'rec_scores', 'dt_polys'
            page_result = result[0] if isinstance(result, list) else result

            if isinstance(page_result, dict):
                # New API format
                rec_texts = page_result.get('rec_texts', [])
                rec_scores = page_result.get('rec_scores', [])
                dt_polys = page_result.get('dt_polys', [])

                for i, text in enumerate(rec_texts):
                    text_lines.append(str(text))
                    if i < len(rec_scores):
                        confidences.append(float(rec_scores[i]))
                    if i < len(dt_polys):
                        boxes.append(dt_polys[i])
            elif isinstance(page_result, list):
                # Old API format fallback
                for line_data in page_result:
                    if len(line_data) >= 2:
                        box = line_data[0]
                        text_info = line_data[1]
                        if text_info and len(text_info) >= 2:
                            text_lines.append(str(text_info[0]))
                            confidences.append(float(text_info[1]))
                            boxes.append(box)

        elapsed_ms = (time.time() - start_time) * 1000
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

        return {
            "page_number": page_num,
            "text": "\\n".join(text_lines),
            "lines": text_lines,
            "num_lines": len(text_lines),
            "avg_confidence": avg_confidence,
            "extraction_time_ms": elapsed_ms,
            "error": None,
        }

    except Exception as e:
        import traceback
        elapsed_ms = (time.time() - start_time) * 1000
        return {
            "page_number": page_num,
            "text": "",
            "lines": [],
            "num_lines": 0,
            "avg_confidence": 0.0,
            "extraction_time_ms": elapsed_ms,
            "error": f"{type(e).__name__}: {str(e)}",
            "traceback": traceback.format_exc(),
        }

if __name__ == "__main__":
    image_path = sys.argv[1]
    page_num = int(sys.argv[2])

    result = process_page(image_path, page_num)

    # Output JSON result to stdout
    print("__RESULT_START__")
    print(json.dumps(result))
    print("__RESULT_END__")
'''


# =============================================================================
# Image Preprocessing
# =============================================================================

def preprocess_image(
    image_path: Path,
    max_dimension: int = DEFAULT_MAX_IMAGE_DIM,
) -> Tuple[Path, bool]:
    """
    Preprocess image to reduce memory footprint.
    Returns (path_to_use, was_preprocessed).
    """
    from PIL import Image

    img = Image.open(image_path)

    # Check if preprocessing needed
    if max(img.size) <= max_dimension and img.mode == "RGB":
        return image_path, False

    # Resize if too large
    if max(img.size) > max_dimension:
        ratio = max_dimension / max(img.size)
        new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
        img = img.resize(new_size, Image.LANCZOS)

    # Convert to RGB
    if img.mode != "RGB":
        img = img.convert("RGB")

    # Save to temp file
    temp_path = Path(tempfile.mktemp(suffix=".jpg"))
    img.save(temp_path, "JPEG", quality=92)

    return temp_path, True


# =============================================================================
# Main Extraction via Subprocess
# =============================================================================

def extract_page_subprocess(
    image_path: Path,
    page_num: int,
    timeout: int = DEFAULT_TIMEOUT,
    preprocess: bool = True,
    max_image_dim: int = DEFAULT_MAX_IMAGE_DIM,
) -> Dict[str, Any]:
    """
    Extract text from a single page using a completely isolated subprocess.

    The subprocess runs a separate Python interpreter, ensuring complete
    memory isolation. When it exits, ALL memory is released.
    """
    # Preprocess image if needed
    process_path = image_path
    temp_file = None

    if preprocess:
        try:
            process_path, was_preprocessed = preprocess_image(
                image_path, max_image_dim
            )
            if was_preprocessed:
                temp_file = process_path
        except Exception as e:
            print(f"Warning: Preprocessing failed for page {page_num}: {e}")

    start_time = time.time()

    try:
        # Run worker script in completely separate Python process
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                WORKER_SCRIPT,
                str(process_path),
                str(page_num),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={
                **os.environ,
                "GLOG_minloglevel": "3",  # Suppress glog output
                "FLAGS_minloglevel": "3",
            },
        )

        # Parse result from stdout
        stdout = result.stdout
        if "__RESULT_START__" in stdout and "__RESULT_END__" in stdout:
            json_str = stdout.split("__RESULT_START__")[1].split("__RESULT_END__")[0].strip()
            page_result = json.loads(json_str)
        else:
            # Check for errors
            error_msg = result.stderr if result.stderr else "No output from subprocess"
            page_result = {
                "page_number": page_num,
                "text": "",
                "lines": [],
                "num_lines": 0,
                "avg_confidence": 0.0,
                "extraction_time_ms": (time.time() - start_time) * 1000,
                "error": f"Subprocess error: {error_msg[:500]}",
            }

    except subprocess.TimeoutExpired:
        page_result = {
            "page_number": page_num,
            "text": "",
            "lines": [],
            "num_lines": 0,
            "avg_confidence": 0.0,
            "extraction_time_ms": timeout * 1000,
            "error": f"Timeout after {timeout} seconds",
        }
    except Exception as e:
        page_result = {
            "page_number": page_num,
            "text": "",
            "lines": [],
            "num_lines": 0,
            "avg_confidence": 0.0,
            "extraction_time_ms": (time.time() - start_time) * 1000,
            "error": f"{type(e).__name__}: {str(e)}",
        }

    # Cleanup temp file
    if temp_file and temp_file.exists():
        try:
            temp_file.unlink()
        except Exception:
            pass

    return page_result


def run_paddle_extraction(
    images_dir: Path,
    output_dir: Path,
    page_range: Optional[Tuple[int, int]] = None,
    timeout: int = DEFAULT_TIMEOUT,
    preprocess: bool = True,
) -> Dict[str, Any]:
    """
    Run PaddleOCR extraction on all page images.

    Each page is processed in a completely isolated subprocess to prevent
    memory accumulation and system freezes.
    """
    import structlog

    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(),
        ]
    )
    logger = structlog.get_logger()

    started_at = datetime.now()

    logger.info(
        "Starting PaddleOCR extraction",
        timeout=timeout,
        preprocess=preprocess,
        subprocess_isolation=True,
    )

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

    # Process pages one by one with subprocess isolation
    pages = []
    full_text_parts = []
    successful = 0
    failed = 0

    for i, page_file in enumerate(page_files):
        page_num = int(page_file.stem.split("_")[-1])

        logger.info(
            "Processing page",
            page=page_num,
            progress=f"{i + 1}/{len(page_files)}",
        )

        # Extract with complete subprocess isolation
        result = extract_page_subprocess(
            image_path=page_file,
            page_num=page_num,
            timeout=timeout,
            preprocess=preprocess,
        )

        # Convert to standard format
        page_result = {
            "text": result.get("text", ""),
            "markdown": result.get("text", ""),
            "tables": [],
            "figures": [],
            "confidence": result.get("avg_confidence"),
            "word_count": len(result.get("text", "").split()),
            "char_count": len(result.get("text", "")),
            "bounding_boxes": None,
            "error": result.get("error"),
            "extraction_time_ms": result.get("extraction_time_ms", 0),
            "estimated_cost_usd": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "page_number": page_num,
        }

        # Track success/failure
        if result.get("error"):
            failed += 1
            logger.warning(
                "Page extraction failed",
                page=page_num,
                error=result.get("error")[:100] if result.get("error") else None,
            )
        else:
            successful += 1
            if result.get("text"):
                full_text_parts.append(result["text"])
            logger.info(
                "Page extracted",
                page=page_num,
                lines=result.get("num_lines", 0),
                time_ms=f"{result.get('extraction_time_ms', 0):.0f}",
            )

        # Save individual page JSON
        page_json_path = pages_dir / f"page_{page_num:03d}.json"
        with open(page_json_path, "w", encoding="utf-8") as f:
            json.dump(page_result, f, indent=2, ensure_ascii=False)

        pages.append(page_result)

        # Force garbage collection in main process
        gc.collect()

    completed_at = datetime.now()
    processing_time = sum(p.get("extraction_time_ms", 0) for p in pages)

    # Build full extraction result
    full_result = {
        "run_id": f"paddle_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "extractor_id": EXTRACTOR_ID,
        "extractor_name": EXTRACTOR_NAME,
        "document_name": "Lufthansa annual report.pdf",
        "document_path": "Lufthansa annual report.pdf",
        "full_text": "\n\n".join(full_text_parts),
        "full_markdown": "\n\n---\n\n".join(full_text_parts),
        "full_html": None,
        "pages": pages,
        "page_alignment_method": "filename",
        "page_alignment_confidence": 1.0,
        "tables": [],
        "figures": [],
        "sections": [],
        "metadata_extracted": {
            "ocr_engine": "PaddleOCR",
            "version": "3.2.0",
            "preprocessing": preprocess,
            "subprocess_isolation": True,
        },
        "input_mode": "page_images",
        "total_pages": len(pages),
        "successful_pages": successful,
        "failed_pages": failed,
        "started_at": started_at.isoformat(),
        "completed_at": completed_at.isoformat(),
        "processing_time_ms": processing_time,
        "time_per_page_ms": processing_time / len(pages) if pages else 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "api_calls": 0,
        "estimated_cost_usd": 0.0,
        "gpu_memory_mb": None,
        "raw_api_response": None,
        "raw_output_format": "text",
        "errors": [p["error"] for p in pages if p.get("error")],
        "warnings": [],
        "success_rate": successful / len(pages) if pages else 0,
    }

    # Save full extraction result
    full_json_path = output_dir / "full_extraction.json"
    with open(full_json_path, "w", encoding="utf-8") as f:
        json.dump(full_result, f, indent=2, ensure_ascii=False)

    # Save full text
    md_path = output_dir / "full_extraction.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(full_result["full_markdown"])

    logger.info(
        "Extraction complete",
        total_pages=len(pages),
        successful=successful,
        failed=failed,
        processing_time_sec=f"{processing_time / 1000:.1f}",
    )

    return full_result


# =============================================================================
# CLI
# =============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Run PaddleOCR extraction with memory-safe subprocess isolation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Memory Safety Features:
  - Each page processed in COMPLETELY SEPARATE Python process
  - Process terminates after each page, releasing ALL memory
  - Timeout protection prevents infinite hangs
  - System remains responsive even if OCR crashes

Examples:
  # Full extraction
  python run_paddle_extraction.py

  # Test on first 10 pages
  python run_paddle_extraction.py --pages 1-10

  # Longer timeout for slow pages
  python run_paddle_extraction.py --timeout 600
        """,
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
        help="Output directory (default: results/E10_YYYYMMDD)",
    )
    parser.add_argument(
        "--pages",
        type=str,
        default=None,
        help="Page range (e.g., '1-50')",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help=f"Timeout per page in seconds (default: {DEFAULT_TIMEOUT})",
    )
    parser.add_argument(
        "--no-preprocess",
        action="store_true",
        help="Skip image preprocessing",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show configuration without running",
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
        output_dir = Path(__file__).parent.parent / "results" / f"{EXTRACTOR_ID}_{timestamp}"

    if args.dry_run:
        print(f"Extractor: {EXTRACTOR_NAME} ({EXTRACTOR_ID})")
        print(f"Images directory: {args.images_dir}")
        print(f"Output directory: {output_dir}")
        print(f"Page range: {page_range or 'all'}")
        print(f"Timeout per page: {args.timeout}s")
        print(f"Preprocess images: {not args.no_preprocess}")
        print(f"Subprocess isolation: True (complete process isolation)")
        return

    # Run extraction
    run_paddle_extraction(
        images_dir=args.images_dir,
        output_dir=output_dir,
        page_range=page_range,
        timeout=args.timeout,
        preprocess=not args.no_preprocess,
    )


if __name__ == "__main__":
    main()
