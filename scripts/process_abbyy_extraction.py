#!/usr/bin/env python3
"""
Process ABBYY FineReader OCR XML output into benchmark format.

Usage:
    python process_abbyy_extraction.py --input /path/to/abbyy.xml
    python process_abbyy_extraction.py --input /path/to/abbyy.xml --output-dir results/abbyy_custom
"""

from __future__ import annotations

import argparse
import json
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any

# Constants
ABBYY_NAMESPACE = "http://www.pdf-tools.com/ocr"
NS = {"ns": ABBYY_NAMESPACE}
ABBYY_COST_PER_PAGE = 0.0018  # USD per page


def parse_bounding_box(bb_str: str | None) -> dict[str, int] | None:
    """Parse 'left top right bottom' format into dict."""
    if not bb_str:
        return None
    parts = bb_str.split()
    if len(parts) != 4:
        return None
    return {
        "left": int(parts[0]),
        "top": int(parts[1]),
        "right": int(parts[2]),
        "bottom": int(parts[3]),
    }


def get_element_text(elem) -> str:
    """Get text content from an element, handling None."""
    return elem.text or "" if elem is not None else ""


def extract_text_from_element(elem, ns: dict) -> list[tuple[str, dict]]:
    """
    Recursively extract all text elements with their attributes.
    Returns list of (text, attributes) tuples.
    """
    results = []

    # Check if this is a text element
    if elem.tag == f"{{{ABBYY_NAMESPACE}}}text" or elem.tag == "text":
        text = get_element_text(elem)
        if text:
            attrs = {
                "bb": elem.get("bb"),
                "suspicious-chars": elem.get("suspicious-chars", ""),
                "font-size": elem.get("font-size"),
                "font-styles": elem.get("font-styles"),
            }
            results.append((text, attrs))

    # Recurse into children
    for child in elem:
        results.extend(extract_text_from_element(child, ns))

    return results


def extract_textblocks_with_position(page_content, ns: dict) -> list[dict]:
    """
    Extract all textblocks with their bounding boxes and content.
    """
    textblocks = []

    for textblock in page_content.iter(f"{{{ABBYY_NAMESPACE}}}textblock"):
        # Get textblock-level attributes
        tb_font_size = textblock.get("font-size")
        tb_font_styles = textblock.get("font-styles")

        # Find all paragraphs in this textblock
        paragraphs = []
        for para in textblock.iter(f"{{{ABBYY_NAMESPACE}}}paragraph"):
            para_bb = parse_bounding_box(para.get("bb"))
            para_font_size = para.get("font-size") or tb_font_size
            para_font_styles = para.get("font-styles") or tb_font_styles

            # Extract text elements
            text_elements = extract_text_from_element(para, ns)
            para_text = " ".join(t for t, _ in text_elements)

            if para_text.strip():
                paragraphs.append(
                    {
                        "text": para_text,
                        "bb": para_bb,
                        "font_size": float(para_font_size) if para_font_size else None,
                        "font_styles": para_font_styles or "",
                        "text_elements": text_elements,
                    }
                )

        if paragraphs:
            # Use first paragraph's bb as textblock position for sorting
            first_bb = paragraphs[0]["bb"]
            textblocks.append(
                {
                    "paragraphs": paragraphs,
                    "y_pos": first_bb["top"] if first_bb else 0,
                    "x_pos": first_bb["left"] if first_bb else 0,
                    "font_size": float(tb_font_size) if tb_font_size else None,
                    "font_styles": tb_font_styles or "",
                }
            )

    return textblocks


def extract_tables(page_content, ns: dict) -> list[dict]:
    """
    Extract tables from ABBYY XML.
    ABBYY has explicit <table> elements with <row> and <cell> structure.
    """
    tables = []

    for table in page_content.iter(f"{{{ABBYY_NAMESPACE}}}table"):
        rows_data = []

        for row in table.iter(f"{{{ABBYY_NAMESPACE}}}row"):
            row_cells = []
            for cell in row.iter(f"{{{ABBYY_NAMESPACE}}}cell"):
                # Extract text from all textblocks/paragraphs in cell
                cell_text_parts = []
                for text_elem in cell.iter(f"{{{ABBYY_NAMESPACE}}}text"):
                    text = get_element_text(text_elem)
                    if text:
                        cell_text_parts.append(text)
                cell_text = " ".join(cell_text_parts)
                row_cells.append(cell_text)

            if row_cells:
                rows_data.append(row_cells)

        if rows_data:
            # Convert to markdown table
            md_lines = []
            if rows_data:
                # Header row
                md_lines.append("| " + " | ".join(rows_data[0]) + " |")
                md_lines.append("| " + " | ".join(["---"] * len(rows_data[0])) + " |")
                # Data rows
                for row in rows_data[1:]:
                    # Pad row if needed
                    while len(row) < len(rows_data[0]):
                        row.append("")
                    md_lines.append("| " + " | ".join(row) + " |")

            tables.append(
                {
                    "markdown": "\n".join(md_lines),
                    "rows": len(rows_data),
                    "columns": len(rows_data[0]) if rows_data else 0,
                }
            )

    return tables


def sort_textblocks_reading_order(
    textblocks: list[dict], y_tolerance: int = 20
) -> list[dict]:
    """
    Sort textblocks by Y position (top to bottom), then X (left to right) within Y bands.
    """
    if not textblocks:
        return []

    # Sort primarily by Y, then by X
    def sort_key(tb):
        y = tb.get("y_pos", 0)
        x = tb.get("x_pos", 0)
        # Round Y to bands to group items on same line
        y_band = y // y_tolerance
        return (y_band, x)

    return sorted(textblocks, key=sort_key)


def calculate_confidence(text_elements: list[tuple[str, dict]]) -> float:
    """
    Calculate confidence from suspicious-chars.
    suspicious-chars contains space-separated indices of uncertain characters.
    """
    total_chars = 0
    suspicious_count = 0

    for text, attrs in text_elements:
        total_chars += len(text)
        suspicious_str = attrs.get("suspicious-chars", "")
        if suspicious_str and suspicious_str.strip():
            # Count space-separated indices
            suspicious_count += len(suspicious_str.split())

    if total_chars == 0:
        return 1.0

    return 1.0 - (suspicious_count / total_chars)


def extract_figures(page_content, ns: dict) -> list[dict]:
    """Extract image elements as figures."""
    figures = []
    seen_bbs = set()

    for img in page_content.iter(f"{{{ABBYY_NAMESPACE}}}image"):
        img_type = img.get("type", "raster")
        bb = img.get("bb")

        # Deduplicate by bounding box
        if bb in seen_bbs:
            continue
        seen_bbs.add(bb)

        figures.append({"type": img_type, "bb": bb})

    return figures


def extract_bounding_boxes(page_content, ns: dict) -> list[dict]:
    """Extract bounding boxes from all text elements."""
    bboxes = []

    for text_elem in page_content.iter(f"{{{ABBYY_NAMESPACE}}}text"):
        text = get_element_text(text_elem)
        if not text:
            continue

        # Get the bounding box - need to combine tf (transform) with bb
        bb = text_elem.get("bb")
        tf = text_elem.get("tf")

        if bb:
            bbox_data = {"text": text, "bb": bb}
            if tf:
                bbox_data["tf"] = tf
            bboxes.append(bbox_data)

    return bboxes


def generate_markdown(textblocks: list[dict], tables: list[dict]) -> str:
    """
    Generate markdown with headings based on font size.
    ≥18pt = H1, ≥14pt = H2, bold ≥12pt = H3
    """
    markdown_parts = []

    for tb in textblocks:
        for para in tb.get("paragraphs", []):
            text = para["text"].strip()
            if not text:
                continue

            font_size = para.get("font_size") or tb.get("font_size") or 10
            font_styles = para.get("font_styles") or tb.get("font_styles") or ""

            # Heading detection by font size
            if font_size >= 18:
                markdown_parts.append(f"# {text}")
            elif font_size >= 14:
                markdown_parts.append(f"## {text}")
            elif font_size >= 12 and "bold" in font_styles:
                markdown_parts.append(f"### {text}")
            elif "bold" in font_styles:
                markdown_parts.append(f"**{text}**")
            else:
                markdown_parts.append(text)

    # Append tables at the end (they're already in reading order from XML)
    for table in tables:
        markdown_parts.append(table["markdown"])

    return "\n\n".join(markdown_parts)


def process_page(page_elem, ns: dict) -> dict[str, Any]:
    """Process a single page into benchmark format."""
    start_time = time.time()

    page_number = int(page_elem.get("page-number", 0))
    page_bb = page_elem.get("bb")
    page_res = page_elem.get("res")

    # Find page-content
    page_content = page_elem.find(f"{{{ABBYY_NAMESPACE}}}page-content")
    if page_content is None:
        # Try without namespace
        page_content = page_elem.find("page-content")

    if page_content is None:
        return create_placeholder_page(page_number)

    # Extract textblocks
    textblocks = extract_textblocks_with_position(page_content, ns)
    sorted_textblocks = sort_textblocks_reading_order(textblocks)

    # Extract tables (ABBYY has explicit table markup)
    tables = extract_tables(page_content, ns)

    # Extract figures
    figures = extract_figures(page_content, ns)

    # Collect all text elements for confidence calculation
    all_text_elements = []
    for tb in sorted_textblocks:
        for para in tb.get("paragraphs", []):
            all_text_elements.extend(para.get("text_elements", []))

    # Build plain text
    text_parts = []
    for tb in sorted_textblocks:
        for para in tb.get("paragraphs", []):
            text_parts.append(para["text"])
    plain_text = "\n".join(text_parts)

    # Generate markdown
    markdown = generate_markdown(sorted_textblocks, tables)

    # Calculate confidence
    confidence = calculate_confidence(all_text_elements)

    # Extract bounding boxes
    bounding_boxes = extract_bounding_boxes(page_content, ns)

    extraction_time = (time.time() - start_time) * 1000

    return {
        "page_number": page_number,
        "text": plain_text,
        "markdown": markdown,
        "tables": [t["markdown"] for t in tables],
        "figures": figures,
        "confidence": round(confidence, 4),
        "word_count": len(plain_text.split()),
        "char_count": len(plain_text),
        "bounding_boxes": bounding_boxes if bounding_boxes else None,
        "error": None,
        "extraction_time_ms": round(extraction_time, 2),
        "estimated_cost_usd": ABBYY_COST_PER_PAGE,
    }


def create_placeholder_page(page_num: int) -> dict[str, Any]:
    """Create placeholder for missing/image-only pages."""
    return {
        "page_number": page_num,
        "text": "",
        "markdown": "",
        "tables": [],
        "figures": [{"type": "image", "description": "Full page image"}],
        "confidence": None,
        "word_count": 0,
        "char_count": 0,
        "bounding_boxes": None,
        "error": None,
        "extraction_time_ms": 0,
        "estimated_cost_usd": ABBYY_COST_PER_PAGE,
    }


def process_abbyy_xml(
    xml_path: Path, output_dir: Path | None, total_pages: int = 403
) -> None:
    """Main processing function."""
    print(f"Processing ABBYY XML: {xml_path}")
    start_time = time.time()

    # Parse XML
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Get total page count from document
    doc_total = root.get("total-page-count")
    if doc_total:
        total_pages = int(doc_total)
        print(f"Document declares {total_pages} pages")

    # Determine output directory
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d")
        output_dir = Path("results") / f"abbyy_{timestamp}"

    output_dir.mkdir(parents=True, exist_ok=True)
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(exist_ok=True)

    print(f"Output directory: {output_dir}")

    # Process each page
    pages_found = {}
    for page_elem in root.iter(f"{{{ABBYY_NAMESPACE}}}page"):
        page_data = process_page(page_elem, NS)
        page_num = page_data["page_number"]
        pages_found[page_num] = page_data

    # Also try without namespace (in case it varies)
    for page_elem in root.iter("page"):
        if page_elem.get("page-number"):
            page_data = process_page(page_elem, NS)
            page_num = page_data["page_number"]
            if page_num not in pages_found:
                pages_found[page_num] = page_data

    print(f"Found {len(pages_found)} pages with content in XML")

    # Create all pages (including placeholders for missing ones)
    all_pages = []
    full_text_parts = []
    full_markdown_parts = []

    for page_num in range(1, total_pages + 1):
        if page_num in pages_found:
            page_data = pages_found[page_num]
        else:
            page_data = create_placeholder_page(page_num)

        all_pages.append(page_data)

        # Write individual page JSON
        page_file = pages_dir / f"page_{page_num:03d}.json"
        with open(page_file, "w", encoding="utf-8") as f:
            json.dump(page_data, f, indent=2, ensure_ascii=False)

        # Accumulate for full document
        if page_data["text"]:
            full_text_parts.append(f"--- Page {page_num} ---\n{page_data['text']}")
            full_markdown_parts.append(
                f"---\n## Page {page_num}\n\n{page_data['markdown']}"
            )

    # Calculate aggregate stats
    total_chars = sum(p["char_count"] for p in all_pages)
    total_words = sum(p["word_count"] for p in all_pages)
    pages_with_content = sum(1 for p in all_pages if p["char_count"] > 0)

    # Calculate average confidence (only for pages with content)
    confidence_values = [
        p["confidence"] for p in all_pages if p["confidence"] is not None
    ]
    avg_confidence = (
        sum(confidence_values) / len(confidence_values) if confidence_values else None
    )

    processing_time = time.time() - start_time

    # Write full extraction JSON
    total_cost = total_pages * ABBYY_COST_PER_PAGE

    full_extraction = {
        "extractor": "ABBYY FineReader",
        "source_file": str(xml_path),
        "processing_timestamp": datetime.now().isoformat(),
        "total_pages": total_pages,
        "pages_with_content": pages_with_content,
        "total_characters": total_chars,
        "total_words": total_words,
        "average_confidence": round(avg_confidence, 4) if avg_confidence else None,
        "processing_time_seconds": round(processing_time, 2),
        "estimated_cost_usd": round(total_cost, 4),
    }

    with open(output_dir / "full_extraction.json", "w", encoding="utf-8") as f:
        json.dump(full_extraction, f, indent=2, ensure_ascii=False)

    # Write full markdown
    full_markdown = "\n\n".join(full_markdown_parts)
    with open(output_dir / "full_extraction.md", "w", encoding="utf-8") as f:
        f.write(full_markdown)

    print(f"\nProcessing complete!")
    print(f"  Total pages: {total_pages}")
    print(f"  Pages with content: {pages_with_content}")
    print(f"  Total characters: {total_chars:,}")
    print(f"  Total words: {total_words:,}")
    print(f"  Average confidence: {avg_confidence:.2%}" if avg_confidence else "  Average confidence: N/A")
    print(f"  Processing time: {processing_time:.2f}s")
    print(f"  Output: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Process ABBYY FineReader OCR XML output into benchmark format."
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="Path to ABBYY XML file"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: results/abbyy_YYYYMMDD)",
    )
    parser.add_argument(
        "--total-pages",
        type=int,
        default=403,
        help="Total page count if not in XML (default: 403)",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: Input file not found: {args.input}")
        return 1

    process_abbyy_xml(args.input, args.output_dir, args.total_pages)
    return 0


if __name__ == "__main__":
    exit(main())
