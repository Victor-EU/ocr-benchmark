#!/usr/bin/env python3
"""
Comprehensive Document Structure Analysis

Analyzes the Landing AI reference extraction to understand:
1. Page-by-page content composition
2. Table distribution and complexity
3. Figure/image distribution
4. Content type classification
5. Text density metrics

This creates the foundation for rule-based evaluation metrics.
"""

import json
import re
import os
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple
from collections import Counter
import statistics


@dataclass
class TableInfo:
    """Information about a single table."""
    table_id: str
    rows: int
    cols: int
    cells: int
    has_header: bool
    has_merged_cells: bool
    cell_content_chars: int  # Total characters in all cells


@dataclass
class PageAnalysis:
    """Comprehensive analysis of a single page."""
    page_number: int

    # Content metrics
    total_chars: int
    total_words: int
    prose_chars: int  # Characters outside tables
    prose_words: int

    # Table metrics
    table_count: int
    tables: List[TableInfo] = field(default_factory=list)
    total_table_cells: int = 0
    table_chars: int = 0  # Characters inside tables

    # Figure metrics
    figure_count: int = 0

    # Structure metrics
    heading_count: int = 0
    list_item_count: int = 0
    footnote_indicators: int = 0

    # Classification
    page_type: str = "unknown"  # cover, toc, narrative, table_heavy, mixed, chart, blank
    table_content_ratio: float = 0.0  # % of content in tables

    # Complexity score (0-100)
    complexity_score: float = 0.0

    # Raw extraction quality indicators
    extraction_time_ms: float = 0.0
    has_error: bool = False


@dataclass
class DocumentProfile:
    """Complete document analysis profile."""
    document_name: str
    total_pages: int

    # Aggregate metrics
    total_chars: int = 0
    total_words: int = 0
    total_tables: int = 0
    total_table_cells: int = 0
    total_figures: int = 0

    # Page type distribution
    page_type_counts: Dict[str, int] = field(default_factory=dict)

    # Content distribution
    avg_words_per_page: float = 0.0
    avg_tables_per_page: float = 0.0
    avg_table_content_ratio: float = 0.0

    # Table complexity
    avg_table_rows: float = 0.0
    avg_table_cols: float = 0.0
    max_table_cells: int = 0

    # Page analyses
    pages: List[PageAnalysis] = field(default_factory=list)

    # Sections (page ranges by type)
    sections: List[Dict] = field(default_factory=list)


def parse_html_tables(text: str) -> List[TableInfo]:
    """Parse HTML tables from text and extract structure info."""
    tables = []

    # Find all <table>...</table> blocks
    table_pattern = r'<table[^>]*>(.*?)</table>'
    table_matches = re.findall(table_pattern, text, re.DOTALL | re.IGNORECASE)

    for i, table_html in enumerate(table_matches):
        # Count rows
        rows = re.findall(r'<tr[^>]*>', table_html, re.IGNORECASE)
        row_count = len(rows)

        # Count cells and detect columns
        cells = re.findall(r'<td[^>]*>(.*?)</td>', table_html, re.DOTALL | re.IGNORECASE)
        cell_count = len(cells)

        # Estimate columns from first row or average
        col_count = cell_count // row_count if row_count > 0 else 0

        # Check for colspan (merged cells)
        has_merged = 'colspan' in table_html.lower() or 'rowspan' in table_html.lower()

        # Check for header row (first row with specific patterns)
        has_header = bool(re.search(r'<tr[^>]*>.*?(2024|2023|Change|Year|€|EUR|in %)',
                                     table_html[:500], re.IGNORECASE | re.DOTALL))

        # Calculate total characters in cells
        cell_chars = sum(len(re.sub(r'<[^>]+>', '', cell)) for cell in cells)

        # Extract table ID if present
        table_id_match = re.search(r'id="([^"]+)"', table_html[:100])
        table_id = table_id_match.group(1) if table_id_match else f"table_{i+1}"

        tables.append(TableInfo(
            table_id=table_id,
            rows=row_count,
            cols=col_count,
            cells=cell_count,
            has_header=has_header,
            has_merged_cells=has_merged,
            cell_content_chars=cell_chars
        ))

    return tables


def count_figures(text: str) -> int:
    """Count figures/images in the text."""
    # Landing AI uses <:: ... : figure::> syntax
    figure_pattern = r'<::[^:]*: figure::>'
    figures = re.findall(figure_pattern, text, re.DOTALL)

    # Also count <!-- image --> markers (from other extractors)
    image_markers = text.count('<!-- image -->')

    return len(figures) + image_markers


def count_headings(text: str) -> int:
    """Count heading-like patterns."""
    # Markdown headings
    md_headings = len(re.findall(r'^#{1,6}\s', text, re.MULTILINE))

    # All-caps lines that look like headings
    caps_headings = len(re.findall(r'^[A-Z][A-Z\s]{10,}$', text, re.MULTILINE))

    return md_headings + caps_headings


def count_list_items(text: str) -> int:
    """Count list items."""
    # Bullet points
    bullets = len(re.findall(r'^[\s]*[-*•■]\s', text, re.MULTILINE))

    # Numbered lists
    numbered = len(re.findall(r'^[\s]*\d+[.)]\s', text, re.MULTILINE))

    return bullets + numbered


def count_footnotes(text: str) -> int:
    """Count footnote indicators."""
    # Superscript numbers like 1), 2), etc.
    footnotes = len(re.findall(r'[¹²³⁴⁵⁶⁷⁸⁹⁰]|\d+\)', text))
    return footnotes


def classify_page(analysis: PageAnalysis) -> str:
    """Classify page type based on content analysis."""

    # Blank or near-blank
    if analysis.total_words < 20:
        return "blank"

    # Cover page (few words, likely has large image area)
    if analysis.total_words < 50 and analysis.figure_count >= 1:
        return "cover"

    # Table of contents (structured lists, specific keywords)
    if analysis.list_item_count > 10 or (analysis.heading_count > 5 and analysis.total_words < 200):
        return "toc"

    # Table-heavy (>60% content in tables)
    if analysis.table_content_ratio > 0.6:
        return "table_heavy"

    # Mixed (tables present but not dominant)
    if analysis.table_count > 0 and analysis.table_content_ratio > 0.2:
        return "mixed"

    # Chart/figure heavy
    if analysis.figure_count >= 2 and analysis.total_words < 300:
        return "chart"

    # Narrative text (mostly prose)
    if analysis.table_count == 0 and analysis.total_words > 100:
        return "narrative"

    return "mixed"


def calculate_complexity(analysis: PageAnalysis) -> float:
    """Calculate a complexity score (0-100) for evaluation weighting."""
    score = 0.0

    # Base score from word count (normalized to ~500 words = 20 points)
    score += min(20, analysis.total_words / 25)

    # Table complexity (up to 40 points)
    if analysis.table_count > 0:
        score += min(15, analysis.table_count * 5)
        score += min(15, analysis.total_table_cells / 20)
        # Bonus for merged cells (harder to extract)
        merged_tables = sum(1 for t in analysis.tables if t.has_merged_cells)
        score += min(10, merged_tables * 5)

    # Structure complexity (up to 20 points)
    score += min(10, analysis.heading_count * 2)
    score += min(10, analysis.list_item_count / 2)

    # Figure complexity (up to 10 points)
    score += min(10, analysis.figure_count * 3)

    # Footnote complexity (up to 10 points)
    score += min(10, analysis.footnote_indicators)

    return min(100, score)


def analyze_page(page_data: dict) -> PageAnalysis:
    """Analyze a single page from Landing AI extraction."""

    page_num = page_data.get('page_number', 0)
    text = page_data.get('text', '') or page_data.get('markdown', '')

    # Parse tables
    tables = parse_html_tables(text)
    table_chars = sum(t.cell_content_chars for t in tables)
    total_table_cells = sum(t.cells for t in tables)

    # Get total metrics
    total_chars = page_data.get('char_count', len(text))
    total_words = page_data.get('word_count', len(text.split()))

    # Calculate prose (non-table) content
    prose_chars = max(0, total_chars - table_chars)
    # Estimate prose words (rough: chars/6)
    prose_words = max(0, total_words - (table_chars // 6))

    # Count other elements
    figure_count = count_figures(text)
    heading_count = count_headings(text)
    list_count = count_list_items(text)
    footnote_count = count_footnotes(text)

    # Calculate table content ratio
    table_ratio = table_chars / total_chars if total_chars > 0 else 0.0

    analysis = PageAnalysis(
        page_number=page_num,
        total_chars=total_chars,
        total_words=total_words,
        prose_chars=prose_chars,
        prose_words=prose_words,
        table_count=len(tables),
        tables=tables,
        total_table_cells=total_table_cells,
        table_chars=table_chars,
        figure_count=figure_count,
        heading_count=heading_count,
        list_item_count=list_count,
        footnote_indicators=footnote_count,
        table_content_ratio=table_ratio,
        extraction_time_ms=page_data.get('extraction_time_ms', 0),
        has_error=page_data.get('error') is not None
    )

    # Classify and score
    analysis.page_type = classify_page(analysis)
    analysis.complexity_score = calculate_complexity(analysis)

    return analysis


def identify_sections(pages: List[PageAnalysis]) -> List[Dict]:
    """Identify document sections based on page type runs."""
    sections = []
    current_section = None

    for page in pages:
        if current_section is None or current_section['type'] != page.page_type:
            if current_section:
                sections.append(current_section)
            current_section = {
                'type': page.page_type,
                'start_page': page.page_number,
                'end_page': page.page_number,
                'page_count': 1
            }
        else:
            current_section['end_page'] = page.page_number
            current_section['page_count'] += 1

    if current_section:
        sections.append(current_section)

    return sections


def analyze_document(pages_dir: Path, document_name: str = "document") -> DocumentProfile:
    """Analyze complete document from Landing AI page extractions."""

    profile = DocumentProfile(
        document_name=document_name,
        total_pages=0
    )

    # Load and analyze each page
    page_files = sorted(pages_dir.glob("page_*.json"))

    for page_file in page_files:
        with open(page_file, 'r', encoding='utf-8') as f:
            page_data = json.load(f)

        analysis = analyze_page(page_data)
        profile.pages.append(analysis)

        # Accumulate totals
        profile.total_chars += analysis.total_chars
        profile.total_words += analysis.total_words
        profile.total_tables += analysis.table_count
        profile.total_table_cells += analysis.total_table_cells
        profile.total_figures += analysis.figure_count

    profile.total_pages = len(profile.pages)

    # Calculate averages
    if profile.total_pages > 0:
        profile.avg_words_per_page = profile.total_words / profile.total_pages
        profile.avg_tables_per_page = profile.total_tables / profile.total_pages

        ratios = [p.table_content_ratio for p in profile.pages]
        profile.avg_table_content_ratio = statistics.mean(ratios)

        # Table stats
        all_tables = [t for p in profile.pages for t in p.tables]
        if all_tables:
            profile.avg_table_rows = statistics.mean([t.rows for t in all_tables])
            profile.avg_table_cols = statistics.mean([t.cols for t in all_tables])
            profile.max_table_cells = max(t.cells for t in all_tables)

    # Count page types
    profile.page_type_counts = Counter(p.page_type for p in profile.pages)

    # Identify sections
    profile.sections = identify_sections(profile.pages)

    return profile


def generate_report(profile: DocumentProfile, output_path: Path) -> str:
    """Generate a comprehensive markdown report."""

    lines = [
        f"# Document Structure Analysis: {profile.document_name}",
        "",
        "## Executive Summary",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Total Pages | {profile.total_pages} |",
        f"| Total Words | {profile.total_words:,} |",
        f"| Total Characters | {profile.total_chars:,} |",
        f"| Total Tables | {profile.total_tables} |",
        f"| Total Table Cells | {profile.total_table_cells:,} |",
        f"| Total Figures | {profile.total_figures} |",
        f"| Avg Words/Page | {profile.avg_words_per_page:.1f} |",
        f"| Avg Tables/Page | {profile.avg_tables_per_page:.2f} |",
        f"| Avg Table Content % | {profile.avg_table_content_ratio*100:.1f}% |",
        "",
        "## Page Type Distribution",
        "",
        "| Page Type | Count | Percentage |",
        "|-----------|-------|------------|",
    ]

    for ptype, count in sorted(profile.page_type_counts.items(), key=lambda x: -x[1]):
        pct = count / profile.total_pages * 100
        lines.append(f"| {ptype} | {count} | {pct:.1f}% |")

    lines.extend([
        "",
        "## Document Sections",
        "",
        "| Section | Type | Pages | Count |",
        "|---------|------|-------|-------|",
    ])

    for i, section in enumerate(profile.sections, 1):
        page_range = f"{section['start_page']}-{section['end_page']}" if section['start_page'] != section['end_page'] else str(section['start_page'])
        lines.append(f"| {i} | {section['type']} | {page_range} | {section['page_count']} |")

    lines.extend([
        "",
        "## Table Complexity Analysis",
        "",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Total Tables | {profile.total_tables} |",
        f"| Avg Rows per Table | {profile.avg_table_rows:.1f} |",
        f"| Avg Columns per Table | {profile.avg_table_cols:.1f} |",
        f"| Max Cells in Single Table | {profile.max_table_cells} |",
        "",
        "## Page-by-Page Analysis",
        "",
        "| Page | Type | Words | Tables | Cells | Figures | Table% | Complexity |",
        "|------|------|-------|--------|-------|---------|--------|------------|",
    ])

    for page in profile.pages:
        lines.append(
            f"| {page.page_number} | {page.page_type} | {page.total_words} | "
            f"{page.table_count} | {page.total_table_cells} | {page.figure_count} | "
            f"{page.table_content_ratio*100:.0f}% | {page.complexity_score:.0f} |"
        )

    # Add detailed table info for pages with tables
    lines.extend([
        "",
        "## Detailed Table Information",
        "",
    ])

    pages_with_tables = [p for p in profile.pages if p.table_count > 0]
    for page in pages_with_tables[:50]:  # Limit to first 50 for readability
        lines.append(f"### Page {page.page_number}")
        lines.append("")
        lines.append("| Table ID | Rows | Cols | Cells | Merged | Header |")
        lines.append("|----------|------|------|-------|--------|--------|")
        for table in page.tables:
            lines.append(
                f"| {table.table_id} | {table.rows} | {table.cols} | "
                f"{table.cells} | {'Yes' if table.has_merged_cells else 'No'} | "
                f"{'Yes' if table.has_header else 'No'} |"
            )
        lines.append("")

    report = "\n".join(lines)

    # Save report
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report)

    return report


def save_profile_json(profile: DocumentProfile, output_path: Path):
    """Save the profile as JSON for programmatic access."""

    # Convert to serializable dict
    data = {
        'document_name': profile.document_name,
        'total_pages': profile.total_pages,
        'total_chars': profile.total_chars,
        'total_words': profile.total_words,
        'total_tables': profile.total_tables,
        'total_table_cells': profile.total_table_cells,
        'total_figures': profile.total_figures,
        'page_type_counts': dict(profile.page_type_counts),
        'avg_words_per_page': profile.avg_words_per_page,
        'avg_tables_per_page': profile.avg_tables_per_page,
        'avg_table_content_ratio': profile.avg_table_content_ratio,
        'avg_table_rows': profile.avg_table_rows,
        'avg_table_cols': profile.avg_table_cols,
        'max_table_cells': profile.max_table_cells,
        'sections': profile.sections,
        'pages': []
    }

    for page in profile.pages:
        page_dict = {
            'page_number': page.page_number,
            'page_type': page.page_type,
            'total_chars': page.total_chars,
            'total_words': page.total_words,
            'prose_chars': page.prose_chars,
            'prose_words': page.prose_words,
            'table_count': page.table_count,
            'total_table_cells': page.total_table_cells,
            'table_chars': page.table_chars,
            'figure_count': page.figure_count,
            'heading_count': page.heading_count,
            'list_item_count': page.list_item_count,
            'footnote_indicators': page.footnote_indicators,
            'table_content_ratio': page.table_content_ratio,
            'complexity_score': page.complexity_score,
            'tables': [asdict(t) for t in page.tables]
        }
        data['pages'].append(page_dict)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Analyze document structure from Landing AI extraction")
    parser.add_argument(
        "--pages-dir",
        type=Path,
        default=Path("/Users/victor/OCR benchmark/results/comparison_20260130/extractions/E06/pages"),
        help="Directory containing page JSON files"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/Users/victor/OCR benchmark/analysis"),
        help="Output directory for analysis results"
    )
    parser.add_argument(
        "--document-name",
        type=str,
        default="Lufthansa Annual Report 2024",
        help="Document name for report"
    )

    args = parser.parse_args()

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Analyzing document from: {args.pages_dir}")

    # Run analysis
    profile = analyze_document(args.pages_dir, args.document_name)

    print(f"Analyzed {profile.total_pages} pages")
    print(f"Found {profile.total_tables} tables with {profile.total_table_cells} cells")
    print(f"Found {profile.total_figures} figures")

    # Generate outputs
    report_path = args.output_dir / "document_structure_report.md"
    json_path = args.output_dir / "document_profile.json"

    generate_report(profile, report_path)
    save_profile_json(profile, json_path)

    print(f"\nReport saved to: {report_path}")
    print(f"JSON profile saved to: {json_path}")

    # Print summary
    print("\n" + "="*60)
    print("DOCUMENT SUMMARY")
    print("="*60)
    print(f"Total Pages: {profile.total_pages}")
    print(f"Total Words: {profile.total_words:,}")
    print(f"Total Tables: {profile.total_tables}")
    print(f"Total Figures: {profile.total_figures}")
    print(f"\nPage Type Distribution:")
    for ptype, count in sorted(profile.page_type_counts.items(), key=lambda x: -x[1]):
        pct = count / profile.total_pages * 100
        print(f"  {ptype}: {count} ({pct:.1f}%)")


if __name__ == "__main__":
    main()
