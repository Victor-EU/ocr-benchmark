"""PDF manipulation utilities."""

from __future__ import annotations

import io
import base64
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import fitz  # PyMuPDF
from PIL import Image


def get_pdf_page_count(pdf_path: Path | str) -> int:
    """Get the number of pages in a PDF."""
    doc = fitz.open(str(pdf_path))
    count = len(doc)
    doc.close()
    return count


def extract_pdf_metadata(pdf_path: Path | str) -> dict[str, Any]:
    """Extract metadata from a PDF."""
    doc = fitz.open(str(pdf_path))
    metadata = {
        "page_count": len(doc),
        "title": doc.metadata.get("title", ""),
        "author": doc.metadata.get("author", ""),
        "subject": doc.metadata.get("subject", ""),
        "keywords": doc.metadata.get("keywords", ""),
        "creator": doc.metadata.get("creator", ""),
        "producer": doc.metadata.get("producer", ""),
        "creation_date": doc.metadata.get("creationDate", ""),
        "modification_date": doc.metadata.get("modDate", ""),
        "file_size_bytes": Path(pdf_path).stat().st_size,
    }
    doc.close()
    return metadata


def pdf_to_images(
    pdf_path: Path | str,
    dpi: int = 300,
    page_range: Optional[tuple[int, int]] = None,
    output_dir: Optional[Path | str] = None,
    format: str = "png",
) -> list[Image.Image] | list[Path]:
    """
    Convert PDF pages to images.

    Args:
        pdf_path: Path to PDF file
        dpi: Resolution in dots per inch
        page_range: Optional (start, end) tuple (1-indexed, inclusive)
        output_dir: If provided, save images to this directory and return paths
        format: Image format (png, jpg)

    Returns:
        List of PIL Images or list of paths if output_dir is provided
    """
    doc = fitz.open(str(pdf_path))

    # Determine page range
    start_page = 0
    end_page = len(doc)
    if page_range:
        start_page = max(0, page_range[0] - 1)  # Convert to 0-indexed
        end_page = min(len(doc), page_range[1])

    # Calculate zoom factor for desired DPI (PyMuPDF default is 72 DPI)
    zoom = dpi / 72
    matrix = fitz.Matrix(zoom, zoom)

    images: list[Image.Image] = []
    paths: list[Path] = []

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    for page_num in range(start_page, end_page):
        page = doc[page_num]
        pix = page.get_pixmap(matrix=matrix)

        # Convert to PIL Image
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        if output_dir:
            # Save to file
            filename = f"page_{page_num + 1:03d}.{format}"
            img_path = output_dir / filename
            img.save(img_path, format.upper())
            paths.append(img_path)
        else:
            images.append(img)

    doc.close()

    return paths if output_dir else images


def image_to_base64(img: Image.Image, format: str = "PNG") -> str:
    """Convert PIL Image to base64 string."""
    buffer = io.BytesIO()
    img.save(buffer, format=format)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def pdf_page_to_base64(pdf_path: Path | str, page_number: int, dpi: int = 150) -> str:
    """
    Convert a single PDF page to base64 image.

    Args:
        pdf_path: Path to PDF file
        page_number: 1-indexed page number
        dpi: Resolution

    Returns:
        Base64 encoded PNG image
    """
    doc = fitz.open(str(pdf_path))
    page = doc[page_number - 1]

    zoom = dpi / 72
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix)

    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    doc.close()

    return image_to_base64(img)


def extract_text_with_pymupdf(pdf_path: Path | str, page_number: Optional[int] = None) -> str | list[str]:
    """
    Extract text from PDF using PyMuPDF.

    Args:
        pdf_path: Path to PDF file
        page_number: If provided, extract only this page (1-indexed)

    Returns:
        Text string if page_number specified, else list of strings per page
    """
    doc = fitz.open(str(pdf_path))

    if page_number is not None:
        text = doc[page_number - 1].get_text()
        doc.close()
        return text

    texts = [page.get_text() for page in doc]
    doc.close()
    return texts


def extract_text_with_positions(pdf_path: Path | str, page_number: int) -> list[dict]:
    """
    Extract text with bounding box positions.

    Args:
        pdf_path: Path to PDF file
        page_number: 1-indexed page number

    Returns:
        List of dicts with 'text' and 'bbox' (x0, y0, x1, y1)
    """
    doc = fitz.open(str(pdf_path))
    page = doc[page_number - 1]

    blocks = page.get_text("dict")["blocks"]
    results = []

    for block in blocks:
        if block["type"] == 0:  # Text block
            for line in block["lines"]:
                for span in line["spans"]:
                    results.append({
                        "text": span["text"],
                        "bbox": {
                            "x0": span["bbox"][0],
                            "y0": span["bbox"][1],
                            "x1": span["bbox"][2],
                            "y1": span["bbox"][3],
                        },
                        "font": span["font"],
                        "size": span["size"],
                    })

    doc.close()
    return results


def estimate_image_tokens(width: int, height: int, detail: str = "high") -> int:
    """
    Estimate GPT-4o tokens for an image.

    Based on OpenAI's documentation:
    - low detail: 85 tokens flat
    - high detail: 170 base + 85 per 512x512 tile
    """
    if detail == "low":
        return 85

    # High detail: resize to fit in 2048x2048, then count 512x512 tiles
    max_dim = 2048
    min_dim = 768

    # Scale to fit
    scale = min(max_dim / max(width, height), 1.0)
    width = int(width * scale)
    height = int(height * scale)

    # Ensure shortest side is at least 768
    if min(width, height) < min_dim:
        scale = min_dim / min(width, height)
        width = int(width * scale)
        height = int(height * scale)

    # Count tiles
    tiles_x = (width + 511) // 512
    tiles_y = (height + 511) // 512

    return 170 + (tiles_x * tiles_y * 85)


def parse_markdown_tables(markdown_text: str, page_number: int = 1) -> list[dict]:
    """
    Parse markdown tables from text and return structured table data.

    Args:
        markdown_text: Text containing markdown tables
        page_number: Page number to assign to extracted tables

    Returns:
        List of dicts with table data:
        - table_id: Unique identifier
        - page_number: Page where table was found
        - headers: List of column headers
        - rows: List of lists (row data)
        - num_rows: Number of data rows
        - num_cols: Number of columns
        - markdown: Original markdown representation
    """
    import re

    tables = []
    lines = markdown_text.split('\n')

    # Find table blocks by looking for consecutive pipe-starting lines
    table_start = None
    table_lines = []

    for i, line in enumerate(lines):
        is_table_line = line.strip().startswith('|') and line.strip().endswith('|')

        if is_table_line:
            if table_start is None:
                table_start = i
            table_lines.append(line.strip())
        else:
            # End of a potential table block
            if table_lines and len(table_lines) >= 2:
                # Check if second line is a separator (allows | inside for multi-column tables)
                separator_pattern = r'^\|[\s|:-]+\|$'
                if len(table_lines) > 1 and re.match(separator_pattern, table_lines[1]):
                    # This is a valid table
                    table_md = '\n'.join(table_lines)
                    parsed = _parse_single_table(table_lines, page_number, len(tables) + 1)
                    if parsed:
                        parsed['markdown'] = table_md
                        tables.append(parsed)

            table_start = None
            table_lines = []

    # Handle table at end of text
    if table_lines and len(table_lines) >= 2:
        separator_pattern = r'^\|[\s|:-]+\|$'
        if len(table_lines) > 1 and re.match(separator_pattern, table_lines[1]):
            table_md = '\n'.join(table_lines)
            parsed = _parse_single_table(table_lines, page_number, len(tables) + 1)
            if parsed:
                parsed['markdown'] = table_md
                tables.append(parsed)

    return tables


def _parse_single_table(lines: list[str], page_number: int, table_idx: int) -> dict | None:
    """Parse a single markdown table from its lines."""
    if len(lines) < 2:
        return None

    # Parse header row
    header_line = lines[0].strip()
    if header_line.startswith('|'):
        header_line = header_line[1:]
    if header_line.endswith('|'):
        header_line = header_line[:-1]
    headers = [cell.strip() for cell in header_line.split('|')]

    # Skip separator row (line 1)
    # Parse data rows (lines 2+)
    rows = []
    for line in lines[2:]:
        line = line.strip()
        if not line or '|' not in line:
            continue
        if line.startswith('|'):
            line = line[1:]
        if line.endswith('|'):
            line = line[:-1]
        row_cells = [cell.strip() for cell in line.split('|')]
        rows.append(row_cells)

    return {
        'table_id': f't{page_number}_{table_idx}',
        'page_number': page_number,
        'headers': headers,
        'rows': rows,
        'num_rows': len(rows),
        'num_cols': len(headers) if headers else (len(rows[0]) if rows else 0),
    }


def create_table_extractions(markdown_text: str, page_number: int = 1) -> list:
    """
    Parse markdown text and create TableExtraction objects.

    Args:
        markdown_text: Text containing markdown tables
        page_number: Page number for the tables

    Returns:
        List of TableExtraction objects
    """
    from ..models.extraction import TableExtraction

    parsed = parse_markdown_tables(markdown_text, page_number)
    tables = []

    for data in parsed:
        tables.append(TableExtraction(
            table_id=data['table_id'],
            page_number=data['page_number'],
            headers=data['headers'],
            rows=data['rows'],
            num_rows=data['num_rows'],
            num_cols=data['num_cols'],
            markdown=data['markdown'],
        ))

    return tables
