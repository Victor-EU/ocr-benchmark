#!/usr/bin/env python3
"""Convert Docling page-by-page results to FullExtractionResult format for benchmarking."""

import json
import sys
import re
from datetime import datetime
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.extraction import (
    FullExtractionResult,
    PageExtraction,
    TableExtraction,
)


def markdown_to_plain(markdown: str) -> str:
    """Convert markdown to plain text."""
    # Remove headers
    text = re.sub(r"^#+\s+", "", markdown, flags=re.MULTILINE)
    # Remove bold/italic
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    # Remove links
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Remove images
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    # Remove HTML comments
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    return text.strip()


def convert_docling_results(
    docling_dir: Path,
    output_dir: Path,
    run_id: str = "docling_benchmark",
) -> FullExtractionResult:
    """Convert Docling page-by-page results to FullExtractionResult."""

    page_results_dir = docling_dir / "page_results"
    summary_file = docling_dir / "extraction_summary.json"
    consolidated_file = docling_dir / "consolidated_extraction.md"

    # Load summary
    with open(summary_file) as f:
        summary = json.load(f)

    # Load consolidated markdown
    with open(consolidated_file) as f:
        full_markdown = f.read()

    # Load individual pages
    pages = []
    all_tables = []
    table_idx = 0

    for page_file in sorted(page_results_dir.glob("page_*.json")):
        with open(page_file) as f:
            page_data = json.load(f)

        page_num = page_data.get("page_number", 0)
        page_md = page_data.get("markdown", "")
        page_text = markdown_to_plain(page_md)

        # Process tables
        page_tables = []
        for t in page_data.get("tables", []):
            table_idx += 1
            table = TableExtraction(
                table_id=f"t{page_num}_{table_idx}",
                page_number=page_num,
                markdown=t.get("markdown", ""),
                headers=[],
                rows=[],
                num_rows=0,
                num_cols=0,
            )
            page_tables.append(table)
            all_tables.append(table)

        page = PageExtraction(
            page_number=page_num,
            text=page_text,
            markdown=page_md,
            tables=page_tables,
            extraction_time_ms=page_data.get("processing_time_seconds", 0) * 1000,
            estimated_cost_usd=0.0,
        )
        pages.append(page)

    # Sort by page number
    pages.sort(key=lambda p: p.page_number)

    # Build full text
    full_text = "\n\n".join([p.text for p in pages])

    # Create result
    result = FullExtractionResult(
        run_id=run_id,
        extractor_id="E03",
        extractor_name="Docling",
        document_name=Path(summary.get("source_pdf", "")).name,
        document_path=summary.get("source_pdf", ""),
        full_text=full_text,
        full_markdown=full_markdown,
        pages=pages,
        tables=all_tables,
        page_alignment_method="native",
        page_alignment_confidence=0.95,
        input_mode="full_pdf",
        total_pages=len(pages),
        successful_pages=summary.get("successful_pages", len(pages)),
        processing_time_ms=summary.get("total_processing_time_seconds", 0) * 1000,
        raw_output_format="markdown",
        raw_api_response={
            "config": summary.get("config", {}),
            "processed_at": summary.get("processed_at", ""),
        },
        estimated_cost_usd=0.0,
    )

    # Save to output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    result.save(output_dir / "full_extraction.json")

    # Also save markdown
    with open(output_dir / "full_extraction.md", "w") as f:
        f.write(full_markdown)

    print(f"Converted Docling results: {len(pages)} pages, {len(all_tables)} tables")
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--docling-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", type=str, default="docling_benchmark")
    args = parser.parse_args()

    convert_docling_results(args.docling_dir, args.output_dir, args.run_id)
