"""Automated comparison metrics for reference benchmark."""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import List, Optional, Tuple

import structlog

logger = structlog.get_logger()


@dataclass
class TextMetrics:
    """Automated text comparison metrics."""

    # Error rates (lower is better, 0 = perfect match)
    character_error_rate: float  # CER: edit distance / reference length
    word_error_rate: float  # WER: word-level edit distance / reference words

    # Similarity scores (higher is better, 1.0 = perfect match)
    sequence_similarity: float  # SequenceMatcher ratio
    word_overlap: float  # Jaccard similarity of word sets

    # Length metrics
    length_ratio: float  # candidate_length / reference_length
    word_count_ratio: float  # candidate_words / reference_words

    # Derived score (0-100, higher is better)
    combined_score: float = 0.0

    def __post_init__(self):
        """Calculate combined score from metrics."""
        # Weight the metrics to produce a 0-100 score
        # Lower error rates = higher score
        cer_score = max(0, 1 - self.character_error_rate) * 100
        wer_score = max(0, 1 - self.word_error_rate) * 100

        # Similarity scores are already 0-1
        seq_score = self.sequence_similarity * 100
        overlap_score = self.word_overlap * 100

        # Penalize length mismatch
        length_penalty = 1.0 - min(abs(1.0 - self.length_ratio), 0.5)  # Max 50% penalty

        # Weighted combination
        self.combined_score = (
            0.25 * cer_score +
            0.25 * wer_score +
            0.30 * seq_score +
            0.20 * overlap_score
        ) * length_penalty


@dataclass
class TableMetrics:
    """Automated table comparison metrics."""

    # Structure metrics
    row_count_match: float  # 1.0 if exact, decreases with difference
    col_count_match: float  # 1.0 if exact, decreases with difference
    header_similarity: float  # Similarity of header content

    # Content metrics
    cell_accuracy: float  # Percentage of cells that match
    data_similarity: float  # Overall data content similarity

    # Derived score (0-100)
    combined_score: float = 0.0

    def __post_init__(self):
        """Calculate combined score."""
        self.combined_score = (
            0.15 * self.row_count_match * 100 +
            0.15 * self.col_count_match * 100 +
            0.20 * self.header_similarity * 100 +
            0.30 * self.cell_accuracy * 100 +
            0.20 * self.data_similarity * 100
        )


def normalize_text(text: str) -> str:
    """Normalize text for comparison."""
    if not text:
        return ""

    # Convert to lowercase
    text = text.lower()

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)

    # Remove common markdown artifacts
    text = re.sub(r'[#*_`\[\]()]', '', text)

    # Normalize numbers (optional - keeps digits)
    # text = re.sub(r'\d+', 'NUM', text)

    return text.strip()


def tokenize(text: str) -> List[str]:
    """Tokenize text into words."""
    normalized = normalize_text(text)
    return normalized.split()


def levenshtein_distance(s1: str, s2: str) -> int:
    """Calculate Levenshtein edit distance between two strings."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def word_level_edit_distance(words1: List[str], words2: List[str]) -> int:
    """Calculate edit distance at word level."""
    if len(words1) < len(words2):
        return word_level_edit_distance(words2, words1)

    if len(words2) == 0:
        return len(words1)

    previous_row = range(len(words2) + 1)
    for i, w1 in enumerate(words1):
        current_row = [i + 1]
        for j, w2 in enumerate(words2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (w1 != w2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def compute_text_metrics(reference: str, candidate: str) -> TextMetrics:
    """
    Compute text comparison metrics between reference and candidate.

    Args:
        reference: The reference text (e.g., Landing AI extraction)
        candidate: The candidate text to compare

    Returns:
        TextMetrics with all comparison scores
    """
    # Handle empty cases
    if not reference and not candidate:
        return TextMetrics(
            character_error_rate=0.0,
            word_error_rate=0.0,
            sequence_similarity=1.0,
            word_overlap=1.0,
            length_ratio=1.0,
            word_count_ratio=1.0,
        )

    if not reference:
        return TextMetrics(
            character_error_rate=1.0,
            word_error_rate=1.0,
            sequence_similarity=0.0,
            word_overlap=0.0,
            length_ratio=float('inf') if candidate else 1.0,
            word_count_ratio=float('inf') if candidate else 1.0,
        )

    if not candidate:
        return TextMetrics(
            character_error_rate=1.0,
            word_error_rate=1.0,
            sequence_similarity=0.0,
            word_overlap=0.0,
            length_ratio=0.0,
            word_count_ratio=0.0,
        )

    # Normalize texts
    ref_norm = normalize_text(reference)
    cand_norm = normalize_text(candidate)

    # Tokenize
    ref_words = tokenize(reference)
    cand_words = tokenize(candidate)

    # Character Error Rate (CER)
    char_distance = levenshtein_distance(ref_norm, cand_norm)
    cer = char_distance / max(len(ref_norm), 1)
    cer = min(cer, 2.0)  # Cap at 200% to avoid extreme values

    # Word Error Rate (WER)
    word_distance = word_level_edit_distance(ref_words, cand_words)
    wer = word_distance / max(len(ref_words), 1)
    wer = min(wer, 2.0)  # Cap at 200%

    # Sequence similarity (SequenceMatcher)
    seq_sim = SequenceMatcher(None, ref_norm, cand_norm).ratio()

    # Word overlap (Jaccard similarity)
    ref_word_set = set(ref_words)
    cand_word_set = set(cand_words)

    if ref_word_set or cand_word_set:
        intersection = len(ref_word_set & cand_word_set)
        union = len(ref_word_set | cand_word_set)
        word_overlap = intersection / union if union > 0 else 0.0
    else:
        word_overlap = 1.0

    # Length ratios
    length_ratio = len(cand_norm) / max(len(ref_norm), 1)
    word_count_ratio = len(cand_words) / max(len(ref_words), 1)

    return TextMetrics(
        character_error_rate=cer,
        word_error_rate=wer,
        sequence_similarity=seq_sim,
        word_overlap=word_overlap,
        length_ratio=length_ratio,
        word_count_ratio=word_count_ratio,
    )


def compute_table_metrics(
    reference_tables: List[dict],
    candidate_tables: List[dict],
) -> TableMetrics:
    """
    Compute table comparison metrics.

    Args:
        reference_tables: List of reference tables (from Landing AI)
        candidate_tables: List of candidate tables to compare

    Returns:
        TableMetrics with all comparison scores
    """
    # Handle empty cases
    if not reference_tables and not candidate_tables:
        return TableMetrics(
            row_count_match=1.0,
            col_count_match=1.0,
            header_similarity=1.0,
            cell_accuracy=1.0,
            data_similarity=1.0,
        )

    if not reference_tables:
        return TableMetrics(
            row_count_match=0.0,
            col_count_match=0.0,
            header_similarity=0.0,
            cell_accuracy=0.0,
            data_similarity=0.0,
        )

    if not candidate_tables:
        return TableMetrics(
            row_count_match=0.0,
            col_count_match=0.0,
            header_similarity=0.0,
            cell_accuracy=0.0,
            data_similarity=0.0,
        )

    # Compare table counts
    table_count_ratio = min(len(candidate_tables), len(reference_tables)) / max(len(reference_tables), 1)

    # Compare each reference table to best matching candidate
    all_row_matches = []
    all_col_matches = []
    all_header_sims = []
    all_cell_accuracies = []
    all_data_sims = []

    for ref_table in reference_tables:
        best_match_score = 0.0
        best_metrics = None

        for cand_table in candidate_tables:
            metrics = _compare_single_table(ref_table, cand_table)
            score = (metrics["row_match"] + metrics["col_match"] + metrics["data_sim"]) / 3

            if score > best_match_score:
                best_match_score = score
                best_metrics = metrics

        if best_metrics:
            all_row_matches.append(best_metrics["row_match"])
            all_col_matches.append(best_metrics["col_match"])
            all_header_sims.append(best_metrics["header_sim"])
            all_cell_accuracies.append(best_metrics["cell_acc"])
            all_data_sims.append(best_metrics["data_sim"])
        else:
            all_row_matches.append(0.0)
            all_col_matches.append(0.0)
            all_header_sims.append(0.0)
            all_cell_accuracies.append(0.0)
            all_data_sims.append(0.0)

    # Average across all tables
    return TableMetrics(
        row_count_match=sum(all_row_matches) / len(all_row_matches) if all_row_matches else 0.0,
        col_count_match=sum(all_col_matches) / len(all_col_matches) if all_col_matches else 0.0,
        header_similarity=sum(all_header_sims) / len(all_header_sims) if all_header_sims else 0.0,
        cell_accuracy=sum(all_cell_accuracies) / len(all_cell_accuracies) if all_cell_accuracies else 0.0,
        data_similarity=sum(all_data_sims) / len(all_data_sims) if all_data_sims else 0.0,
    )


def _compare_single_table(ref_table: dict, cand_table: dict) -> dict:
    """Compare two individual tables."""
    ref_rows = ref_table.get("num_rows", 0) or len(ref_table.get("rows", []))
    ref_cols = ref_table.get("num_cols", 0) or len(ref_table.get("headers", []))
    cand_rows = cand_table.get("num_rows", 0) or len(cand_table.get("rows", []))
    cand_cols = cand_table.get("num_cols", 0) or len(cand_table.get("headers", []))

    # Row count match
    if ref_rows == 0 and cand_rows == 0:
        row_match = 1.0
    elif ref_rows == 0 or cand_rows == 0:
        row_match = 0.0
    else:
        row_match = 1.0 - abs(ref_rows - cand_rows) / max(ref_rows, cand_rows)

    # Column count match
    if ref_cols == 0 and cand_cols == 0:
        col_match = 1.0
    elif ref_cols == 0 or cand_cols == 0:
        col_match = 0.0
    else:
        col_match = 1.0 - abs(ref_cols - cand_cols) / max(ref_cols, cand_cols)

    # Header similarity
    ref_headers = ref_table.get("headers", [])
    cand_headers = cand_table.get("headers", [])

    if not ref_headers and not cand_headers:
        header_sim = 1.0
    elif not ref_headers or not cand_headers:
        header_sim = 0.0
    else:
        ref_header_str = " ".join(str(h) for h in ref_headers)
        cand_header_str = " ".join(str(h) for h in cand_headers)
        header_sim = SequenceMatcher(None, normalize_text(ref_header_str), normalize_text(cand_header_str)).ratio()

    # Cell accuracy and data similarity
    ref_rows_data = ref_table.get("rows", [])
    cand_rows_data = cand_table.get("rows", [])

    if not ref_rows_data and not cand_rows_data:
        cell_acc = 1.0
        data_sim = 1.0
    elif not ref_rows_data or not cand_rows_data:
        cell_acc = 0.0
        data_sim = 0.0
    else:
        # Compare cell by cell
        matching_cells = 0
        total_cells = 0

        all_ref_text = []
        all_cand_text = []

        for i in range(min(len(ref_rows_data), len(cand_rows_data))):
            ref_row = ref_rows_data[i]
            cand_row = cand_rows_data[i]

            for j in range(min(len(ref_row), len(cand_row))):
                ref_cell = normalize_text(str(ref_row[j]))
                cand_cell = normalize_text(str(cand_row[j]))

                total_cells += 1
                if ref_cell == cand_cell:
                    matching_cells += 1

                all_ref_text.append(ref_cell)
                all_cand_text.append(cand_cell)

        cell_acc = matching_cells / total_cells if total_cells > 0 else 0.0

        # Overall data similarity
        ref_all = " ".join(all_ref_text)
        cand_all = " ".join(all_cand_text)
        data_sim = SequenceMatcher(None, ref_all, cand_all).ratio()

    return {
        "row_match": row_match,
        "col_match": col_match,
        "header_sim": header_sim,
        "cell_acc": cell_acc,
        "data_sim": data_sim,
    }
