"""
Text Content Scorer - Benchmark 1: Raw Information Extraction

This module evaluates how much TEXT CONTENT was extracted, ignoring formatting.

Key Principle:
    "# Heading" and "Heading" contain the SAME information.
    "**bold**" and "bold" contain the SAME information.

Metrics:
    - Word Recall: % of reference words found in candidate
    - Word Precision: % of candidate words that match reference
    - Word F1: Harmonic mean of recall and precision
    - Sequence Similarity: Measures word order preservation
    - Character Recall: Catches partial word matches

This is 100% rule-based and deterministic - no LLM required.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple
import statistics

from .normalizer import (
    normalize_for_comparison,
    normalize_to_pure_content,
    NormalizedText,
)


@dataclass
class TextContentScore:
    """Score for text content extraction quality."""

    # Word-level metrics (0-1)
    word_recall: float = 0.0
    word_precision: float = 0.0
    word_f1: float = 0.0

    # Sequence metrics (0-1)
    sequence_similarity: float = 0.0

    # Character metrics (0-1)
    char_recall: float = 0.0
    char_precision: float = 0.0

    # Combined score (0-100)
    combined_score: float = 0.0

    # Metadata
    reference_words: int = 0
    candidate_words: int = 0
    matched_words: int = 0
    missing_words: List[str] = field(default_factory=list)
    extra_words: List[str] = field(default_factory=list)

    # Edge case flags
    is_empty_reference: bool = False
    is_empty_candidate: bool = False

    def to_dict(self) -> dict:
        return {
            'word_recall': self.word_recall,
            'word_precision': self.word_precision,
            'word_f1': self.word_f1,
            'sequence_similarity': self.sequence_similarity,
            'char_recall': self.char_recall,
            'char_precision': self.char_precision,
            'combined_score': self.combined_score,
            'reference_words': self.reference_words,
            'candidate_words': self.candidate_words,
            'matched_words': self.matched_words,
            'missing_words_sample': self.missing_words[:20],  # Limit for JSON
            'extra_words_sample': self.extra_words[:20],
            'is_empty_reference': self.is_empty_reference,
            'is_empty_candidate': self.is_empty_candidate,
        }


@dataclass
class PageTextScore:
    """Text score for a single page."""
    page_number: int
    score: TextContentScore
    complexity_weight: float = 1.0


@dataclass
class DocumentTextScore:
    """Aggregated text score for entire document."""
    extractor_id: str
    extractor_name: str

    # Aggregate scores
    mean_score: float = 0.0
    weighted_mean_score: float = 0.0
    median_score: float = 0.0
    min_score: float = 0.0
    max_score: float = 0.0
    std_dev: float = 0.0

    # Component averages
    mean_word_recall: float = 0.0
    mean_word_precision: float = 0.0
    mean_word_f1: float = 0.0
    mean_sequence_similarity: float = 0.0

    # Per-page scores
    page_scores: List[PageTextScore] = field(default_factory=list)

    # Statistics
    total_pages: int = 0
    pages_with_issues: int = 0  # Score < 50

    def to_dict(self) -> dict:
        return {
            'extractor_id': self.extractor_id,
            'extractor_name': self.extractor_name,
            'mean_score': self.mean_score,
            'weighted_mean_score': self.weighted_mean_score,
            'median_score': self.median_score,
            'min_score': self.min_score,
            'max_score': self.max_score,
            'std_dev': self.std_dev,
            'mean_word_recall': self.mean_word_recall,
            'mean_word_precision': self.mean_word_precision,
            'mean_word_f1': self.mean_word_f1,
            'mean_sequence_similarity': self.mean_sequence_similarity,
            'total_pages': self.total_pages,
            'pages_with_issues': self.pages_with_issues,
        }


class TextContentScorer:
    """
    Compares text content between reference and candidate extractions.

    This scorer focuses on CONTENT, not FORMAT. It answers:
    "How much of the reference text was captured?"
    """

    # Weights for combined score
    WEIGHTS = {
        'word_f1': 0.50,           # Primary: content match
        'sequence_similarity': 0.30,  # Secondary: word order
        'char_recall': 0.20,       # Tertiary: character coverage
    }

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        """
        Initialize scorer.

        Args:
            weights: Optional custom weights for score combination
        """
        self.weights = weights or self.WEIGHTS

    def score_text(
        self,
        reference: str,
        candidate: str,
    ) -> TextContentScore:
        """
        Score candidate text against reference.

        Args:
            reference: Reference text (ground truth)
            candidate: Candidate text (to evaluate)

        Returns:
            TextContentScore with all metrics
        """
        # Normalize both texts
        ref_norm = normalize_for_comparison(reference)
        cand_norm = normalize_for_comparison(candidate)

        # Handle edge cases
        if ref_norm.word_count == 0 and cand_norm.word_count == 0:
            return TextContentScore(
                combined_score=100.0,
                is_empty_reference=True,
                is_empty_candidate=True,
            )

        if ref_norm.word_count == 0:
            return TextContentScore(
                combined_score=0.0,
                is_empty_reference=True,
                candidate_words=cand_norm.word_count,
            )

        if cand_norm.word_count == 0:
            return TextContentScore(
                combined_score=0.0,
                is_empty_candidate=True,
                reference_words=ref_norm.word_count,
                missing_words=ref_norm.tokens[:50],
            )

        # Word-level metrics
        intersection = ref_norm.token_set & cand_norm.token_set
        matched_count = len(intersection)

        word_recall = matched_count / len(ref_norm.token_set)
        word_precision = matched_count / len(cand_norm.token_set)

        if word_recall + word_precision > 0:
            word_f1 = 2 * word_recall * word_precision / (word_recall + word_precision)
        else:
            word_f1 = 0.0

        # Sequence similarity (captures word order)
        seq_sim = SequenceMatcher(
            None,
            ref_norm.normalized,
            cand_norm.normalized
        ).ratio()

        # Character-level metrics
        ref_chars = set(ref_norm.normalized.replace(' ', ''))
        cand_chars = set(cand_norm.normalized.replace(' ', ''))

        if ref_chars:
            char_recall = len(ref_chars & cand_chars) / len(ref_chars)
        else:
            char_recall = 1.0

        if cand_chars:
            char_precision = len(ref_chars & cand_chars) / len(cand_chars)
        else:
            char_precision = 0.0

        # Missing and extra words
        missing = list(ref_norm.token_set - cand_norm.token_set)
        extra = list(cand_norm.token_set - ref_norm.token_set)

        # Combined score
        combined_score = (
            self.weights['word_f1'] * word_f1 +
            self.weights['sequence_similarity'] * seq_sim +
            self.weights['char_recall'] * char_recall
        ) * 100

        return TextContentScore(
            word_recall=word_recall,
            word_precision=word_precision,
            word_f1=word_f1,
            sequence_similarity=seq_sim,
            char_recall=char_recall,
            char_precision=char_precision,
            combined_score=combined_score,
            reference_words=ref_norm.word_count,
            candidate_words=cand_norm.word_count,
            matched_words=matched_count,
            missing_words=missing[:100],  # Limit size
            extra_words=extra[:100],
        )

    def score_page(
        self,
        reference_text: str,
        candidate_text: str,
        page_number: int,
        complexity_weight: float = 1.0,
    ) -> PageTextScore:
        """
        Score a single page.

        Args:
            reference_text: Reference page content
            candidate_text: Candidate page content
            page_number: Page number (1-indexed)
            complexity_weight: Weight based on page complexity

        Returns:
            PageTextScore
        """
        score = self.score_text(reference_text, candidate_text)

        return PageTextScore(
            page_number=page_number,
            score=score,
            complexity_weight=complexity_weight,
        )

    def score_document(
        self,
        reference_pages: Dict[int, str],
        candidate_pages: Dict[int, str],
        complexity_weights: Optional[Dict[int, float]] = None,
        extractor_id: str = "unknown",
        extractor_name: str = "Unknown Extractor",
    ) -> DocumentTextScore:
        """
        Score an entire document.

        Args:
            reference_pages: Dict of page_number -> text for reference
            candidate_pages: Dict of page_number -> text for candidate
            complexity_weights: Optional dict of page_number -> weight
            extractor_id: Extractor identifier
            extractor_name: Human-readable extractor name

        Returns:
            DocumentTextScore with aggregated metrics
        """
        complexity_weights = complexity_weights or {}
        page_scores: List[PageTextScore] = []

        for page_num in sorted(reference_pages.keys()):
            ref_text = reference_pages.get(page_num, "")
            cand_text = candidate_pages.get(page_num, "")
            weight = complexity_weights.get(page_num, 1.0)

            page_score = self.score_page(
                ref_text, cand_text, page_num, weight
            )
            page_scores.append(page_score)

        # Calculate aggregates
        if not page_scores:
            return DocumentTextScore(
                extractor_id=extractor_id,
                extractor_name=extractor_name,
            )

        scores = [p.score.combined_score for p in page_scores]
        weights = [p.complexity_weight for p in page_scores]

        # Weighted mean
        total_weight = sum(weights)
        if total_weight > 0:
            weighted_mean = sum(
                s * w for s, w in zip(scores, weights)
            ) / total_weight
        else:
            weighted_mean = statistics.mean(scores)

        return DocumentTextScore(
            extractor_id=extractor_id,
            extractor_name=extractor_name,
            mean_score=statistics.mean(scores),
            weighted_mean_score=weighted_mean,
            median_score=statistics.median(scores),
            min_score=min(scores),
            max_score=max(scores),
            std_dev=statistics.stdev(scores) if len(scores) > 1 else 0.0,
            mean_word_recall=statistics.mean([p.score.word_recall for p in page_scores]),
            mean_word_precision=statistics.mean([p.score.word_precision for p in page_scores]),
            mean_word_f1=statistics.mean([p.score.word_f1 for p in page_scores]),
            mean_sequence_similarity=statistics.mean([p.score.sequence_similarity for p in page_scores]),
            page_scores=page_scores,
            total_pages=len(page_scores),
            pages_with_issues=sum(1 for s in scores if s < 50),
        )


def compute_text_content_score(reference: str, candidate: str) -> dict:
    """
    Convenience function for quick scoring.

    Args:
        reference: Reference text
        candidate: Candidate text

    Returns:
        Dict with score details
    """
    scorer = TextContentScorer()
    score = scorer.score_text(reference, candidate)
    return score.to_dict()
