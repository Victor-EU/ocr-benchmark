"""
Structure Scorer - Benchmark 3: Layout and Structure Quality

This module evaluates how well document STRUCTURE was preserved.

Metrics (rule-based):
    - Heading Preservation: Were headings detected and formatted?
    - List Preservation: Were lists correctly structured?
    - Figure Detection: Were figures/images marked?
    - Paragraph Structure: Were paragraphs properly separated?

Note: Some aspects of layout quality require human/LLM judgment.
This scorer focuses on what CAN be measured objectively.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import statistics


@dataclass
class StructureScore:
    """Score for structural element preservation."""

    # Element counts - reference
    ref_headings: int = 0
    ref_lists: int = 0
    ref_list_items: int = 0
    ref_figures: int = 0
    ref_paragraphs: int = 0

    # Element counts - candidate
    cand_headings: int = 0
    cand_lists: int = 0
    cand_list_items: int = 0
    cand_figures: int = 0
    cand_paragraphs: int = 0

    # Preservation rates (0-1)
    heading_preservation: float = 0.0
    list_preservation: float = 0.0
    figure_preservation: float = 0.0
    paragraph_preservation: float = 0.0

    # Combined score (0-100)
    combined_score: float = 0.0

    # Minimal structure flag
    minimal_structure: bool = False  # True if reference has very little structure

    def to_dict(self) -> dict:
        return {
            'ref_headings': self.ref_headings,
            'ref_lists': self.ref_lists,
            'ref_list_items': self.ref_list_items,
            'ref_figures': self.ref_figures,
            'ref_paragraphs': self.ref_paragraphs,
            'cand_headings': self.cand_headings,
            'cand_lists': self.cand_lists,
            'cand_list_items': self.cand_list_items,
            'cand_figures': self.cand_figures,
            'cand_paragraphs': self.cand_paragraphs,
            'heading_preservation': self.heading_preservation,
            'list_preservation': self.list_preservation,
            'figure_preservation': self.figure_preservation,
            'paragraph_preservation': self.paragraph_preservation,
            'combined_score': self.combined_score,
            'minimal_structure': self.minimal_structure,
        }


@dataclass
class PageStructureScore:
    """Structure score for a single page."""
    page_number: int
    score: StructureScore
    complexity_weight: float = 1.0


@dataclass
class DocumentStructureScore:
    """Aggregated structure score for entire document."""
    extractor_id: str
    extractor_name: str

    # Aggregate scores
    mean_score: float = 0.0
    weighted_mean_score: float = 0.0

    # Component averages
    mean_heading_preservation: float = 0.0
    mean_list_preservation: float = 0.0
    mean_figure_preservation: float = 0.0

    # Totals
    total_ref_headings: int = 0
    total_cand_headings: int = 0
    total_ref_figures: int = 0
    total_cand_figures: int = 0

    # Page statistics
    pages_with_structure: int = 0
    pages_minimal_structure: int = 0

    # Per-page scores
    page_scores: List[PageStructureScore] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            'extractor_id': self.extractor_id,
            'extractor_name': self.extractor_name,
            'mean_score': self.mean_score,
            'weighted_mean_score': self.weighted_mean_score,
            'mean_heading_preservation': self.mean_heading_preservation,
            'mean_list_preservation': self.mean_list_preservation,
            'mean_figure_preservation': self.mean_figure_preservation,
            'total_ref_headings': self.total_ref_headings,
            'total_cand_headings': self.total_cand_headings,
            'total_ref_figures': self.total_ref_figures,
            'total_cand_figures': self.total_cand_figures,
            'pages_with_structure': self.pages_with_structure,
            'pages_minimal_structure': self.pages_minimal_structure,
        }


class StructureScorer:
    """
    Compares structural elements between reference and candidate.

    Focuses on:
    1. Headings (markdown # or HTML h1-h6)
    2. Lists (bullets and numbered)
    3. Figures/images
    4. Paragraph breaks
    """

    # Weights for combined score
    WEIGHTS = {
        'headings': 0.35,
        'lists': 0.25,
        'figures': 0.25,
        'paragraphs': 0.15,
    }

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        """Initialize scorer with optional custom weights."""
        self.weights = weights or self.WEIGHTS

    def count_headings(self, text: str) -> int:
        """Count heading elements."""
        count = 0

        # Markdown headings (# to ######)
        count += len(re.findall(r'^#{1,6}\s+\S', text, re.MULTILINE))

        # HTML headings
        count += len(re.findall(r'<h[1-6][^>]*>', text, re.IGNORECASE))

        # ALL CAPS lines that look like headings (>10 chars, standalone)
        caps_pattern = r'^[A-Z][A-Z\s]{10,}$'
        caps_matches = re.findall(caps_pattern, text, re.MULTILINE)
        # Filter to only obvious headings
        count += sum(1 for m in caps_matches if len(m.split()) <= 8)

        return count

    def count_lists(self, text: str) -> tuple:
        """Count list structures and items."""
        list_items = 0

        # Markdown unordered lists
        list_items += len(re.findall(r'^[\s]*[-*+•■]\s+\S', text, re.MULTILINE))

        # Markdown ordered lists
        list_items += len(re.findall(r'^[\s]*\d+[.)]\s+\S', text, re.MULTILINE))

        # HTML list items
        list_items += len(re.findall(r'<li[^>]*>', text, re.IGNORECASE))

        # Estimate number of lists (consecutive items)
        # Simple heuristic: groups of list items
        lists = max(1, list_items // 3) if list_items > 0 else 0

        return lists, list_items

    def count_figures(self, text: str) -> int:
        """Count figure/image markers."""
        count = 0

        # Landing AI figure syntax
        count += len(re.findall(r'<::[^:]*: figure::>', text, re.DOTALL))

        # Markdown image markers
        count += text.count('<!-- image -->')

        # Standard markdown images
        count += len(re.findall(r'!\[([^\]]*)\]\([^)]+\)', text))

        # HTML img tags
        count += len(re.findall(r'<img[^>]*>', text, re.IGNORECASE))

        # Figure tags
        count += len(re.findall(r'<figure[^>]*>', text, re.IGNORECASE))

        return count

    def count_paragraphs(self, text: str) -> int:
        """Count paragraph breaks."""
        # Count double newlines (paragraph separators)
        paragraphs = len(re.findall(r'\n\s*\n', text))

        # HTML paragraphs
        paragraphs += len(re.findall(r'<p[^>]*>', text, re.IGNORECASE))

        return max(1, paragraphs)

    def calculate_preservation(
        self,
        ref_count: int,
        cand_count: int,
        tolerance: float = 0.3
    ) -> float:
        """
        Calculate preservation rate with tolerance for overcounting.

        We allow some tolerance because different extractors may
        detect structure at different granularities.

        Args:
            ref_count: Reference element count
            cand_count: Candidate element count
            tolerance: Allowed variance (e.g., 0.3 = 30% over/under is ok)

        Returns:
            Preservation rate 0-1
        """
        if ref_count == 0:
            # No structure in reference
            # Penalize if candidate "hallucinates" lots of structure
            if cand_count == 0:
                return 1.0
            elif cand_count <= 3:
                return 0.8  # Minor overcounting
            else:
                return 0.5  # Significant overcounting

        if cand_count == 0:
            return 0.0  # Missed all structure

        # Calculate ratio
        ratio = cand_count / ref_count

        if 1 - tolerance <= ratio <= 1 + tolerance:
            # Within tolerance
            return 1.0
        elif ratio < 1:
            # Under-counting (missed some)
            return ratio
        else:
            # Over-counting (detected extra)
            # Penalize less severely than under-counting
            return max(0.5, 1.0 - (ratio - 1) / 2)

    def score_structure(
        self,
        reference: str,
        candidate: str,
    ) -> StructureScore:
        """
        Score structural preservation.

        Args:
            reference: Reference text
            candidate: Candidate text

        Returns:
            StructureScore
        """
        # Count elements in reference
        ref_headings = self.count_headings(reference)
        ref_lists, ref_list_items = self.count_lists(reference)
        ref_figures = self.count_figures(reference)
        ref_paragraphs = self.count_paragraphs(reference)

        # Count elements in candidate
        cand_headings = self.count_headings(candidate)
        cand_lists, cand_list_items = self.count_lists(candidate)
        cand_figures = self.count_figures(candidate)
        cand_paragraphs = self.count_paragraphs(candidate)

        # Determine if minimal structure
        total_ref_structure = ref_headings + ref_lists + ref_figures
        minimal = total_ref_structure <= 1

        # Calculate preservation rates
        heading_pres = self.calculate_preservation(ref_headings, cand_headings)
        list_pres = self.calculate_preservation(ref_list_items, cand_list_items)
        figure_pres = self.calculate_preservation(ref_figures, cand_figures)
        para_pres = self.calculate_preservation(ref_paragraphs, cand_paragraphs, tolerance=0.5)

        # Combined score
        combined = (
            self.weights['headings'] * heading_pres +
            self.weights['lists'] * list_pres +
            self.weights['figures'] * figure_pres +
            self.weights['paragraphs'] * para_pres
        ) * 100

        return StructureScore(
            ref_headings=ref_headings,
            ref_lists=ref_lists,
            ref_list_items=ref_list_items,
            ref_figures=ref_figures,
            ref_paragraphs=ref_paragraphs,
            cand_headings=cand_headings,
            cand_lists=cand_lists,
            cand_list_items=cand_list_items,
            cand_figures=cand_figures,
            cand_paragraphs=cand_paragraphs,
            heading_preservation=heading_pres,
            list_preservation=list_pres,
            figure_preservation=figure_pres,
            paragraph_preservation=para_pres,
            combined_score=combined,
            minimal_structure=minimal,
        )

    def score_page(
        self,
        reference_text: str,
        candidate_text: str,
        page_number: int,
        complexity_weight: float = 1.0,
    ) -> PageStructureScore:
        """Score structure for a single page."""
        score = self.score_structure(reference_text, candidate_text)

        return PageStructureScore(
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
    ) -> DocumentStructureScore:
        """Score structure for entire document."""
        complexity_weights = complexity_weights or {}
        page_scores: List[PageStructureScore] = []

        total_ref_headings = 0
        total_cand_headings = 0
        total_ref_figures = 0
        total_cand_figures = 0

        for page_num in sorted(reference_pages.keys()):
            ref_text = reference_pages.get(page_num, "")
            cand_text = candidate_pages.get(page_num, "")
            weight = complexity_weights.get(page_num, 1.0)

            page_score = self.score_page(ref_text, cand_text, page_num, weight)
            page_scores.append(page_score)

            total_ref_headings += page_score.score.ref_headings
            total_cand_headings += page_score.score.cand_headings
            total_ref_figures += page_score.score.ref_figures
            total_cand_figures += page_score.score.cand_figures

        if not page_scores:
            return DocumentStructureScore(
                extractor_id=extractor_id,
                extractor_name=extractor_name,
            )

        # Filter to pages with structure
        pages_with_structure = [p for p in page_scores if not p.score.minimal_structure]
        pages_minimal = [p for p in page_scores if p.score.minimal_structure]

        # Calculate averages
        all_scores = [p.score.combined_score for p in page_scores]
        all_weights = [p.complexity_weight for p in page_scores]

        mean_score = statistics.mean(all_scores)
        total_weight = sum(all_weights)
        weighted_mean = sum(s * w for s, w in zip(all_scores, all_weights)) / total_weight if total_weight > 0 else mean_score

        # Component averages (from pages with structure)
        if pages_with_structure:
            mean_heading = statistics.mean([p.score.heading_preservation for p in pages_with_structure])
            mean_list = statistics.mean([p.score.list_preservation for p in pages_with_structure])
            mean_figure = statistics.mean([p.score.figure_preservation for p in pages_with_structure])
        else:
            mean_heading = mean_list = mean_figure = 1.0

        return DocumentStructureScore(
            extractor_id=extractor_id,
            extractor_name=extractor_name,
            mean_score=mean_score,
            weighted_mean_score=weighted_mean,
            mean_heading_preservation=mean_heading,
            mean_list_preservation=mean_list,
            mean_figure_preservation=mean_figure,
            total_ref_headings=total_ref_headings,
            total_cand_headings=total_cand_headings,
            total_ref_figures=total_ref_figures,
            total_cand_figures=total_cand_figures,
            pages_with_structure=len(pages_with_structure),
            pages_minimal_structure=len(pages_minimal),
            page_scores=page_scores,
        )
