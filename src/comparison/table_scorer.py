"""
Table Extraction Scorer - Benchmark 2: Table Extraction Quality

This module evaluates how accurately TABLES were extracted.

Metrics:
    - Detection Rate: % of reference tables found
    - False Positive Rate: % of candidate tables that don't exist
    - Structure Accuracy: Row/column count accuracy
    - Header Accuracy: Header text accuracy
    - Content Accuracy: Cell-by-cell content accuracy

This is 100% rule-based and deterministic - no LLM required.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import statistics

from .normalizer import normalize_to_pure_content, normalize_number
from .table_matcher import (
    TableData,
    TableMatch,
    TableMatchResult,
    match_tables,
)


@dataclass
class TableExtractionScore:
    """Score for table extraction quality on a single page or table."""

    # Detection metrics (0-1)
    detection_rate: float = 0.0  # Found tables / expected tables
    false_positive_rate: float = 0.0  # Extra tables / total candidate tables

    # Structure metrics (0-1)
    structure_accuracy: float = 0.0  # Row/column match
    header_accuracy: float = 0.0  # Header text match

    # Content metrics (0-1)
    cell_accuracy: float = 0.0  # Cell content match
    numeric_accuracy: float = 0.0  # Numeric value accuracy

    # Combined score (0-100)
    combined_score: float = 0.0

    # Counts
    tables_expected: int = 0
    tables_found: int = 0
    tables_matched: int = 0
    tables_extra: int = 0
    cells_expected: int = 0
    cells_matched: int = 0

    # Flag for pages with no tables
    no_tables_expected: bool = False

    def to_dict(self) -> dict:
        return {
            'detection_rate': self.detection_rate,
            'false_positive_rate': self.false_positive_rate,
            'structure_accuracy': self.structure_accuracy,
            'header_accuracy': self.header_accuracy,
            'cell_accuracy': self.cell_accuracy,
            'numeric_accuracy': self.numeric_accuracy,
            'combined_score': self.combined_score,
            'tables_expected': self.tables_expected,
            'tables_found': self.tables_found,
            'tables_matched': self.tables_matched,
            'tables_extra': self.tables_extra,
            'cells_expected': self.cells_expected,
            'cells_matched': self.cells_matched,
            'no_tables_expected': self.no_tables_expected,
        }


@dataclass
class PageTableScore:
    """Table extraction score for a single page."""
    page_number: int
    score: TableExtractionScore
    complexity_weight: float = 1.0
    match_details: Optional[TableMatchResult] = None


@dataclass
class DocumentTableScore:
    """Aggregated table score for entire document."""
    extractor_id: str
    extractor_name: str

    # Aggregate scores (only for pages with tables)
    mean_score: float = 0.0
    weighted_mean_score: float = 0.0
    median_score: float = 0.0

    # Component averages
    mean_detection_rate: float = 0.0
    mean_structure_accuracy: float = 0.0
    mean_cell_accuracy: float = 0.0

    # Overall statistics
    total_tables_expected: int = 0
    total_tables_found: int = 0
    total_tables_matched: int = 0
    overall_detection_rate: float = 0.0

    # Page statistics
    pages_with_tables: int = 0
    pages_without_tables: int = 0
    pages_with_issues: int = 0  # Score < 50 on pages with tables

    # Per-page scores
    page_scores: List[PageTableScore] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            'extractor_id': self.extractor_id,
            'extractor_name': self.extractor_name,
            'mean_score': self.mean_score,
            'weighted_mean_score': self.weighted_mean_score,
            'median_score': self.median_score,
            'mean_detection_rate': self.mean_detection_rate,
            'mean_structure_accuracy': self.mean_structure_accuracy,
            'mean_cell_accuracy': self.mean_cell_accuracy,
            'total_tables_expected': self.total_tables_expected,
            'total_tables_found': self.total_tables_found,
            'total_tables_matched': self.total_tables_matched,
            'overall_detection_rate': self.overall_detection_rate,
            'pages_with_tables': self.pages_with_tables,
            'pages_without_tables': self.pages_without_tables,
            'pages_with_issues': self.pages_with_issues,
        }


class TableExtractionScorer:
    """
    Compares table extraction between reference and candidate.

    Focuses on:
    1. Did we find all the tables? (Detection)
    2. Is the structure correct? (Rows/Columns)
    3. Is the content accurate? (Cell values)
    """

    # Weights for combined score
    WEIGHTS = {
        'detection': 0.25,      # Found the tables
        'no_false_pos': 0.10,   # Didn't hallucinate tables
        'structure': 0.15,      # Correct structure
        'headers': 0.15,        # Correct headers
        'content': 0.35,        # Correct cell content
    }

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        """Initialize scorer with optional custom weights."""
        self.weights = weights or self.WEIGHTS

    def parse_tables_from_html(self, text: str, page_number: int = 0) -> List[TableData]:
        """
        Extract tables from HTML-formatted text.

        Landing AI uses HTML table format, so we parse that.
        """
        tables = []

        # Find all <table>...</table> blocks
        table_pattern = r'<table[^>]*id="([^"]*)"[^>]*>(.*?)</table>'
        matches = re.findall(table_pattern, text, re.DOTALL | re.IGNORECASE)

        for table_id, table_html in matches:
            table_data = TableData.from_html(
                f"<table>{table_html}</table>",
                table_id=table_id,
                page_number=page_number
            )
            tables.append(table_data)

        # Also try without ID
        if not tables:
            simple_pattern = r'<table[^>]*>(.*?)</table>'
            simple_matches = re.findall(simple_pattern, text, re.DOTALL | re.IGNORECASE)
            for i, table_html in enumerate(simple_matches):
                table_data = TableData.from_html(
                    f"<table>{table_html}</table>",
                    table_id=f"table_{i+1}",
                    page_number=page_number
                )
                tables.append(table_data)

        return tables

    def parse_tables_from_markdown(self, text: str, page_number: int = 0) -> List[TableData]:
        """
        Extract tables from markdown-formatted text.

        Looks for pipe-delimited table format.
        """
        tables = []
        lines = text.split('\n')

        table_lines = []
        in_table = False

        for line in lines:
            is_table_line = '|' in line and line.strip().startswith('|')

            if is_table_line:
                in_table = True
                table_lines.append(line.strip())
            elif in_table and table_lines:
                # End of table
                if len(table_lines) >= 2:
                    table = self._parse_markdown_table(table_lines, page_number, len(tables) + 1)
                    if table:
                        tables.append(table)
                table_lines = []
                in_table = False

        # Handle table at end of text
        if table_lines and len(table_lines) >= 2:
            table = self._parse_markdown_table(table_lines, page_number, len(tables) + 1)
            if table:
                tables.append(table)

        return tables

    def _parse_markdown_table(
        self,
        lines: List[str],
        page_number: int,
        table_idx: int
    ) -> Optional[TableData]:
        """Parse a markdown table from its lines."""
        if len(lines) < 2:
            return None

        # Check for separator row
        if not re.match(r'^\|[\s|:-]+\|$', lines[1]):
            return None

        # Parse header
        header_line = lines[0].strip('|')
        headers = [cell.strip() for cell in header_line.split('|')]

        # Parse data rows
        rows = []
        for line in lines[2:]:
            line = line.strip('|')
            cells = [cell.strip() for cell in line.split('|')]
            rows.append(cells)

        all_cells = headers + [cell for row in rows for cell in row]
        raw_text = ' '.join(all_cells)

        return TableData(
            table_id=f"md_table_{table_idx}",
            page_number=page_number,
            headers=headers,
            rows=rows,
            num_rows=len(rows),
            num_cols=len(headers),
            raw_text=raw_text,
        )

    def score_tables(
        self,
        reference_tables: List[TableData],
        candidate_tables: List[TableData],
    ) -> TableExtractionScore:
        """
        Score candidate tables against reference tables.

        Args:
            reference_tables: Expected tables
            candidate_tables: Extracted tables

        Returns:
            TableExtractionScore
        """
        # Handle no tables case
        if not reference_tables and not candidate_tables:
            return TableExtractionScore(
                combined_score=100.0,
                no_tables_expected=True,
                detection_rate=1.0,
            )

        if not reference_tables:
            # Candidate found tables where none exist
            return TableExtractionScore(
                combined_score=50.0,  # Penalty for hallucinating
                no_tables_expected=True,
                tables_found=len(candidate_tables),
                tables_extra=len(candidate_tables),
                false_positive_rate=1.0,
            )

        if not candidate_tables:
            # No tables detected
            return TableExtractionScore(
                combined_score=0.0,
                detection_rate=0.0,
                tables_expected=len(reference_tables),
            )

        # Match tables
        match_result = match_tables(reference_tables, candidate_tables)

        # Calculate metrics
        detection_rate = match_result.detection_rate
        false_positive_rate = match_result.false_positive_rate

        # Structure and content accuracy from matched tables
        if match_result.matches:
            structure_scores = [m.structure_match for m in match_result.matches]
            content_scores = [m.content_match for m in match_result.matches]

            structure_accuracy = statistics.mean(structure_scores)
            cell_accuracy = statistics.mean(content_scores)

            # Header accuracy
            header_scores = []
            for match in match_result.matches:
                ref_headers = ' '.join(match.reference_table.headers)
                cand_headers = ' '.join(match.candidate_table.headers)
                ref_norm = normalize_to_pure_content(ref_headers)
                cand_norm = normalize_to_pure_content(cand_headers)
                if ref_norm or cand_norm:
                    from difflib import SequenceMatcher
                    header_scores.append(SequenceMatcher(None, ref_norm, cand_norm).ratio())
                else:
                    header_scores.append(1.0)

            header_accuracy = statistics.mean(header_scores) if header_scores else 0.0

        else:
            structure_accuracy = 0.0
            cell_accuracy = 0.0
            header_accuracy = 0.0

        # Count cells
        cells_expected = sum(
            len(t.headers) + sum(len(row) for row in t.rows)
            for t in reference_tables
        )
        cells_matched = sum(
            int(m.content_match * (len(m.reference_table.headers) +
                sum(len(row) for row in m.reference_table.rows)))
            for m in match_result.matches
        )

        # Combined score
        combined = (
            self.weights['detection'] * detection_rate +
            self.weights['no_false_pos'] * (1 - false_positive_rate) +
            self.weights['structure'] * structure_accuracy +
            self.weights['headers'] * header_accuracy +
            self.weights['content'] * cell_accuracy
        ) * 100

        return TableExtractionScore(
            detection_rate=detection_rate,
            false_positive_rate=false_positive_rate,
            structure_accuracy=structure_accuracy,
            header_accuracy=header_accuracy,
            cell_accuracy=cell_accuracy,
            combined_score=combined,
            tables_expected=len(reference_tables),
            tables_found=len(candidate_tables),
            tables_matched=len(match_result.matches),
            tables_extra=len(match_result.unmatched_candidate),
            cells_expected=cells_expected,
            cells_matched=cells_matched,
        )

    def score_page(
        self,
        reference_text: str,
        candidate_text: str,
        page_number: int,
        complexity_weight: float = 1.0,
    ) -> PageTableScore:
        """
        Score table extraction for a single page.

        Args:
            reference_text: Reference page content (HTML or markdown)
            candidate_text: Candidate page content
            page_number: Page number
            complexity_weight: Complexity-based weight

        Returns:
            PageTableScore
        """
        # Parse tables from both
        ref_tables = self.parse_tables_from_html(reference_text, page_number)
        if not ref_tables:
            ref_tables = self.parse_tables_from_markdown(reference_text, page_number)

        cand_tables = self.parse_tables_from_html(candidate_text, page_number)
        if not cand_tables:
            cand_tables = self.parse_tables_from_markdown(candidate_text, page_number)

        # Score
        score = self.score_tables(ref_tables, cand_tables)

        # Get match details
        match_result = match_tables(ref_tables, cand_tables) if ref_tables or cand_tables else None

        return PageTableScore(
            page_number=page_number,
            score=score,
            complexity_weight=complexity_weight,
            match_details=match_result,
        )

    def score_document(
        self,
        reference_pages: Dict[int, str],
        candidate_pages: Dict[int, str],
        complexity_weights: Optional[Dict[int, float]] = None,
        extractor_id: str = "unknown",
        extractor_name: str = "Unknown Extractor",
    ) -> DocumentTableScore:
        """
        Score table extraction for entire document.

        Args:
            reference_pages: Dict of page_number -> text
            candidate_pages: Dict of page_number -> text
            complexity_weights: Optional complexity weights
            extractor_id: Extractor identifier
            extractor_name: Extractor name

        Returns:
            DocumentTableScore
        """
        complexity_weights = complexity_weights or {}
        page_scores: List[PageTableScore] = []

        total_tables_expected = 0
        total_tables_found = 0
        total_tables_matched = 0

        for page_num in sorted(reference_pages.keys()):
            ref_text = reference_pages.get(page_num, "")
            cand_text = candidate_pages.get(page_num, "")
            weight = complexity_weights.get(page_num, 1.0)

            page_score = self.score_page(ref_text, cand_text, page_num, weight)
            page_scores.append(page_score)

            total_tables_expected += page_score.score.tables_expected
            total_tables_found += page_score.score.tables_found
            total_tables_matched += page_score.score.tables_matched

        # Calculate aggregates (only for pages with tables)
        pages_with_tables = [p for p in page_scores if not p.score.no_tables_expected]

        if not pages_with_tables:
            return DocumentTableScore(
                extractor_id=extractor_id,
                extractor_name=extractor_name,
                mean_score=100.0,  # No tables to evaluate
                pages_without_tables=len(page_scores),
                page_scores=page_scores,
            )

        scores = [p.score.combined_score for p in pages_with_tables]
        weights = [p.complexity_weight for p in pages_with_tables]

        total_weight = sum(weights)
        if total_weight > 0:
            weighted_mean = sum(s * w for s, w in zip(scores, weights)) / total_weight
        else:
            weighted_mean = statistics.mean(scores)

        overall_detection = total_tables_matched / total_tables_expected if total_tables_expected > 0 else 1.0

        return DocumentTableScore(
            extractor_id=extractor_id,
            extractor_name=extractor_name,
            mean_score=statistics.mean(scores),
            weighted_mean_score=weighted_mean,
            median_score=statistics.median(scores),
            mean_detection_rate=statistics.mean([p.score.detection_rate for p in pages_with_tables]),
            mean_structure_accuracy=statistics.mean([p.score.structure_accuracy for p in pages_with_tables]),
            mean_cell_accuracy=statistics.mean([p.score.cell_accuracy for p in pages_with_tables]),
            total_tables_expected=total_tables_expected,
            total_tables_found=total_tables_found,
            total_tables_matched=total_tables_matched,
            overall_detection_rate=overall_detection,
            pages_with_tables=len(pages_with_tables),
            pages_without_tables=len(page_scores) - len(pages_with_tables),
            pages_with_issues=sum(1 for s in scores if s < 50),
            page_scores=page_scores,
        )
