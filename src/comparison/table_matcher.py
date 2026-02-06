"""
Table Matching Algorithm

Matches reference tables to candidate tables using optimal assignment.
Uses the Hungarian algorithm (scipy.optimize.linear_sum_assignment) for
optimal bipartite matching based on content similarity.

Key Challenge:
    - Extractors may find different numbers of tables
    - Table order may differ
    - Need to identify which candidate table corresponds to which reference

Solution:
    1. Compute similarity matrix between all ref-cand table pairs
    2. Use Hungarian algorithm for optimal assignment
    3. Filter matches below similarity threshold
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple

from .normalizer import normalize_to_pure_content


@dataclass
class TableData:
    """Standardized table representation for comparison."""
    table_id: str
    page_number: int
    headers: List[str]
    rows: List[List[str]]
    num_rows: int
    num_cols: int
    raw_text: str  # Flattened content for text matching

    @classmethod
    def from_html(cls, html: str, table_id: str = "", page_number: int = 0) -> "TableData":
        """Parse HTML table into TableData."""
        # Extract rows
        row_pattern = r'<tr[^>]*>(.*?)</tr>'
        rows_html = re.findall(row_pattern, html, re.DOTALL | re.IGNORECASE)

        headers = []
        rows = []

        for i, row_html in enumerate(rows_html):
            # Extract cells
            cell_pattern = r'<td[^>]*>(.*?)</td>'
            cells_html = re.findall(cell_pattern, row_html, re.DOTALL | re.IGNORECASE)

            # Clean cell content
            cells = []
            for cell in cells_html:
                # Remove HTML tags
                text = re.sub(r'<[^>]+>', '', cell)
                text = text.strip()
                cells.append(text)

            if i == 0 and not headers:
                # Treat first row as header if it looks like one
                headers = cells
            else:
                rows.append(cells)

        # Calculate dimensions
        num_rows = len(rows)
        num_cols = len(headers) if headers else (len(rows[0]) if rows else 0)

        # Create raw text for matching
        all_cells = headers + [cell for row in rows for cell in row]
        raw_text = ' '.join(all_cells)

        return cls(
            table_id=table_id,
            page_number=page_number,
            headers=headers,
            rows=rows,
            num_rows=num_rows,
            num_cols=num_cols,
            raw_text=raw_text,
        )

    @classmethod
    def from_dict(cls, data: dict, page_number: int = 0) -> "TableData":
        """Create from dictionary representation."""
        headers = data.get('headers', [])
        rows = data.get('rows', [])

        # Ensure all values are strings
        headers = [str(h) for h in headers]
        rows = [[str(cell) for cell in row] for row in rows]

        all_cells = headers + [cell for row in rows for cell in row]
        raw_text = ' '.join(all_cells)

        return cls(
            table_id=data.get('table_id', ''),
            page_number=page_number,
            headers=headers,
            rows=rows,
            num_rows=len(rows),
            num_cols=len(headers) if headers else (len(rows[0]) if rows else 0),
            raw_text=raw_text,
        )


@dataclass
class TableMatch:
    """A matched pair of tables."""
    reference_table: TableData
    candidate_table: TableData
    similarity_score: float
    structure_match: float  # How well rows/cols match
    content_match: float    # How well cell content matches


@dataclass
class TableMatchResult:
    """Result of table matching for a page or document."""
    matches: List[TableMatch]
    unmatched_reference: List[TableData]  # Tables in reference not matched
    unmatched_candidate: List[TableData]  # Tables in candidate not matched
    detection_rate: float  # matched / reference
    false_positive_rate: float  # unmatched_candidate / candidate


def compute_table_similarity(ref: TableData, cand: TableData) -> float:
    """
    Compute similarity between two tables for matching purposes.

    Combines:
    - Structure similarity (row/column counts)
    - Content similarity (cell text overlap)

    Args:
        ref: Reference table
        cand: Candidate table

    Returns:
        Similarity score 0-1
    """
    # Structure similarity
    if ref.num_rows > 0 and cand.num_rows > 0:
        row_sim = 1 - abs(ref.num_rows - cand.num_rows) / max(ref.num_rows, cand.num_rows)
    else:
        row_sim = 1.0 if ref.num_rows == cand.num_rows else 0.0

    if ref.num_cols > 0 and cand.num_cols > 0:
        col_sim = 1 - abs(ref.num_cols - cand.num_cols) / max(ref.num_cols, cand.num_cols)
    else:
        col_sim = 1.0 if ref.num_cols == cand.num_cols else 0.0

    structure_sim = (row_sim + col_sim) / 2

    # Content similarity (using normalized text)
    ref_norm = normalize_to_pure_content(ref.raw_text)
    cand_norm = normalize_to_pure_content(cand.raw_text)

    if not ref_norm and not cand_norm:
        content_sim = 1.0
    elif not ref_norm or not cand_norm:
        content_sim = 0.0
    else:
        content_sim = SequenceMatcher(None, ref_norm, cand_norm).ratio()

    # Weighted combination (content is more important)
    return 0.3 * structure_sim + 0.7 * content_sim


def match_tables(
    reference_tables: List[TableData],
    candidate_tables: List[TableData],
    min_similarity: float = 0.3,
) -> TableMatchResult:
    """
    Match reference tables to candidate tables using optimal assignment.

    Uses the Hungarian algorithm for optimal bipartite matching.

    Args:
        reference_tables: List of reference tables
        candidate_tables: List of candidate tables
        min_similarity: Minimum similarity threshold for a valid match

    Returns:
        TableMatchResult with matches and unmatched tables
    """
    # Handle edge cases
    if not reference_tables and not candidate_tables:
        return TableMatchResult(
            matches=[],
            unmatched_reference=[],
            unmatched_candidate=[],
            detection_rate=1.0,
            false_positive_rate=0.0,
        )

    if not reference_tables:
        return TableMatchResult(
            matches=[],
            unmatched_reference=[],
            unmatched_candidate=candidate_tables,
            detection_rate=1.0,
            false_positive_rate=1.0,
        )

    if not candidate_tables:
        return TableMatchResult(
            matches=[],
            unmatched_reference=reference_tables,
            unmatched_candidate=[],
            detection_rate=0.0,
            false_positive_rate=0.0,
        )

    n_ref = len(reference_tables)
    n_cand = len(candidate_tables)

    # Build similarity matrix
    # We need to handle asymmetric sizes by padding
    max_size = max(n_ref, n_cand)
    similarity_matrix = [[0.0] * max_size for _ in range(max_size)]

    for i, ref in enumerate(reference_tables):
        for j, cand in enumerate(candidate_tables):
            similarity_matrix[i][j] = compute_table_similarity(ref, cand)

    # Use Hungarian algorithm (scipy if available, else greedy)
    try:
        from scipy.optimize import linear_sum_assignment

        # Convert to cost matrix (negative similarity for minimization)
        import numpy as np
        cost_matrix = np.array([[-s for s in row] for row in similarity_matrix])

        row_indices, col_indices = linear_sum_assignment(cost_matrix)

        assignments = list(zip(row_indices, col_indices))

    except ImportError:
        # Fallback: greedy matching
        assignments = _greedy_match(similarity_matrix, n_ref, n_cand)

    # Build matches from assignments
    matches = []
    matched_ref_indices = set()
    matched_cand_indices = set()

    for ref_idx, cand_idx in assignments:
        if ref_idx >= n_ref or cand_idx >= n_cand:
            continue  # Skip padding

        similarity = similarity_matrix[ref_idx][cand_idx]

        if similarity >= min_similarity:
            ref_table = reference_tables[ref_idx]
            cand_table = candidate_tables[cand_idx]

            # Calculate detailed match scores
            structure_match = _compute_structure_match(ref_table, cand_table)
            content_match = _compute_content_match(ref_table, cand_table)

            matches.append(TableMatch(
                reference_table=ref_table,
                candidate_table=cand_table,
                similarity_score=similarity,
                structure_match=structure_match,
                content_match=content_match,
            ))

            matched_ref_indices.add(ref_idx)
            matched_cand_indices.add(cand_idx)

    # Identify unmatched
    unmatched_ref = [
        reference_tables[i] for i in range(n_ref)
        if i not in matched_ref_indices
    ]
    unmatched_cand = [
        candidate_tables[i] for i in range(n_cand)
        if i not in matched_cand_indices
    ]

    # Calculate rates
    detection_rate = len(matches) / n_ref if n_ref > 0 else 1.0
    false_positive_rate = len(unmatched_cand) / n_cand if n_cand > 0 else 0.0

    return TableMatchResult(
        matches=matches,
        unmatched_reference=unmatched_ref,
        unmatched_candidate=unmatched_cand,
        detection_rate=detection_rate,
        false_positive_rate=false_positive_rate,
    )


def _greedy_match(
    similarity_matrix: List[List[float]],
    n_ref: int,
    n_cand: int
) -> List[Tuple[int, int]]:
    """Greedy matching fallback when scipy not available."""
    assignments = []
    used_ref = set()
    used_cand = set()

    # Find matches in order of decreasing similarity
    pairs = []
    for i in range(n_ref):
        for j in range(n_cand):
            pairs.append((similarity_matrix[i][j], i, j))

    pairs.sort(reverse=True)

    for sim, i, j in pairs:
        if i not in used_ref and j not in used_cand:
            assignments.append((i, j))
            used_ref.add(i)
            used_cand.add(j)

    return assignments


def _compute_structure_match(ref: TableData, cand: TableData) -> float:
    """Compute how well table structures match."""
    if ref.num_rows == 0 and cand.num_rows == 0:
        row_match = 1.0
    elif ref.num_rows == 0 or cand.num_rows == 0:
        row_match = 0.0
    else:
        row_match = 1 - abs(ref.num_rows - cand.num_rows) / max(ref.num_rows, cand.num_rows)

    if ref.num_cols == 0 and cand.num_cols == 0:
        col_match = 1.0
    elif ref.num_cols == 0 or cand.num_cols == 0:
        col_match = 0.0
    else:
        col_match = 1 - abs(ref.num_cols - cand.num_cols) / max(ref.num_cols, cand.num_cols)

    return (row_match + col_match) / 2


def _compute_content_match(ref: TableData, cand: TableData) -> float:
    """Compute cell content accuracy between matched tables."""
    # Get all cells from both tables
    ref_cells = ref.headers + [cell for row in ref.rows for cell in row]
    cand_cells = cand.headers + [cell for row in cand.rows for cell in row]

    if not ref_cells and not cand_cells:
        return 1.0

    if not ref_cells or not cand_cells:
        return 0.0

    # Normalize cells
    ref_norm = [normalize_to_pure_content(c) for c in ref_cells]
    cand_norm = [normalize_to_pure_content(c) for c in cand_cells]

    # Count matches (order-independent for robustness)
    ref_set = set(ref_norm)
    cand_set = set(cand_norm)

    if not ref_set:
        return 1.0 if not cand_set else 0.5

    intersection = ref_set & cand_set
    recall = len(intersection) / len(ref_set)

    return recall
