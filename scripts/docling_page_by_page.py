#!/usr/bin/env python3
"""Process PDF page-by-page with Docling and consolidate results."""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import fitz  # PyMuPDF
import structlog

logger = structlog.get_logger()


def split_pdf_to_pages(pdf_path: Path, output_dir: Path) -> list[Path]:
    """Split PDF into individual page PDFs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    page_paths = []

    for page_num in range(len(doc)):
        page_pdf = fitz.open()
        page_pdf.insert_pdf(doc, from_page=page_num, to_page=page_num)

        page_path = output_dir / f"page_{page_num + 1:04d}.pdf"
        page_pdf.save(str(page_path))
        page_pdf.close()
        page_paths.append(page_path)

    doc.close()
    logger.info("Split PDF into pages", total_pages=len(page_paths))
    return page_paths


def process_page_with_docling(page_path: Path, config: dict) -> dict:
    """Process a single page with Docling."""
    from docling.document_converter import DocumentConverter
    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import PdfFormatOption
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        TableStructureOptions,
        AcceleratorOptions,
        EasyOcrOptions,
        TableFormerMode,
    )

    # Create pipeline options
    accelerator_options = AcceleratorOptions(
        num_threads=config.get("num_threads", 4),
        device=config.get("device", "mps"),
    )

    table_options = TableStructureOptions(do_cell_matching=True)
    table_options.mode = TableFormerMode.ACCURATE

    ocr_options = EasyOcrOptions(
        force_full_page_ocr=config.get("force_full_page_ocr", True),
        lang=config.get("ocr_lang", ["en", "de"]),
    )

    pipeline_options = PdfPipelineOptions(
        do_ocr=True,
        do_table_structure=True,
        table_structure_options=table_options,
        accelerator_options=accelerator_options,
        ocr_options=ocr_options,
    )

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )

    start_time = time.time()
    doc_result = converter.convert(str(page_path))
    elapsed = time.time() - start_time

    markdown = doc_result.document.export_to_markdown()

    # Extract tables
    tables = []
    for idx, table in enumerate(doc_result.document.tables):
        table_md = table.export_to_markdown() if hasattr(table, "export_to_markdown") else ""
        tables.append({
            "table_id": f"t{idx + 1}",
            "markdown": table_md,
        })

    return {
        "markdown": markdown,
        "tables": tables,
        "processing_time_seconds": elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description="Process PDF page-by-page with Docling")
    parser.add_argument("--pdf", required=True, help="Path to input PDF")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--start-page", type=int, default=1, help="Start page (1-indexed)")
    parser.add_argument("--end-page", type=int, default=None, help="End page (1-indexed)")
    parser.add_argument("--device", default="mps", help="Device (mps, cpu, cuda)")
    parser.add_argument("--force-full-page-ocr", action="store_true", default=True)
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Directories
    pages_dir = output_dir / "pages"
    results_dir = output_dir / "page_results"
    pages_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    # Config
    config = {
        "device": args.device,
        "force_full_page_ocr": args.force_full_page_ocr,
        "ocr_lang": ["en", "de"],
        "num_threads": 4,
    }

    # Split PDF
    logger.info("Splitting PDF into individual pages", pdf=str(pdf_path))
    page_paths = split_pdf_to_pages(pdf_path, pages_dir)

    # Determine page range
    start_idx = args.start_page - 1
    end_idx = args.end_page if args.end_page else len(page_paths)
    page_paths = page_paths[start_idx:end_idx]

    logger.info("Processing pages", start=args.start_page, end=end_idx, total=len(page_paths))

    # Process each page
    all_results = []
    failed_pages = []
    total_time = 0

    for i, page_path in enumerate(page_paths):
        page_num = start_idx + i + 1
        result_file = results_dir / f"page_{page_num:04d}.json"

        # Skip if already processed
        if result_file.exists():
            logger.info("Page already processed, skipping", page=page_num)
            with open(result_file) as f:
                all_results.append(json.load(f))
            continue

        logger.info("Processing page", page=page_num, total=len(page_paths), progress=f"{i+1}/{len(page_paths)}")

        try:
            result = process_page_with_docling(page_path, config)
            result["page_number"] = page_num
            result["status"] = "success"

            # Save individual result
            with open(result_file, "w") as f:
                json.dump(result, f, indent=2)

            all_results.append(result)
            total_time += result["processing_time_seconds"]

            logger.info(
                "Page processed",
                page=page_num,
                time=f"{result['processing_time_seconds']:.1f}s",
                tables=len(result["tables"]),
            )

        except Exception as e:
            logger.error("Failed to process page", page=page_num, error=str(e))
            failed_pages.append({"page": page_num, "error": str(e)})
            all_results.append({
                "page_number": page_num,
                "status": "error",
                "error": str(e),
                "markdown": "",
                "tables": [],
            })

    # Consolidate results
    logger.info("Consolidating results")

    # Sort by page number
    all_results.sort(key=lambda x: x.get("page_number", 0))

    # Create consolidated markdown
    consolidated_md = []
    consolidated_md.append(f"# OCR Extraction Results\n")
    consolidated_md.append(f"Source: {pdf_path.name}\n")
    consolidated_md.append(f"Processed: {datetime.now().isoformat()}\n")
    consolidated_md.append(f"Total pages: {len(all_results)}\n")
    consolidated_md.append(f"Total processing time: {total_time:.1f}s\n\n")
    consolidated_md.append("---\n\n")

    for result in all_results:
        page_num = result.get("page_number", 0)
        consolidated_md.append(f"## Page {page_num}\n\n")

        if result.get("status") == "error":
            consolidated_md.append(f"**Error:** {result.get('error', 'Unknown error')}\n\n")
        else:
            consolidated_md.append(result.get("markdown", ""))
            consolidated_md.append("\n\n")

        consolidated_md.append("---\n\n")

    # Save consolidated markdown
    consolidated_path = output_dir / "consolidated_extraction.md"
    with open(consolidated_path, "w") as f:
        f.write("".join(consolidated_md))

    # Save summary JSON
    summary = {
        "source_pdf": str(pdf_path),
        "total_pages": len(all_results),
        "successful_pages": len([r for r in all_results if r.get("status") == "success"]),
        "failed_pages": failed_pages,
        "total_processing_time_seconds": total_time,
        "average_time_per_page_seconds": total_time / len(all_results) if all_results else 0,
        "config": config,
        "processed_at": datetime.now().isoformat(),
    }

    summary_path = output_dir / "extraction_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "Processing complete",
        total_pages=len(all_results),
        successful=summary["successful_pages"],
        failed=len(failed_pages),
        total_time=f"{total_time:.1f}s",
        output=str(consolidated_path),
    )

    if failed_pages:
        logger.warning("Some pages failed", failed=failed_pages)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
