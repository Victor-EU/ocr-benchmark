"""Multi-strategy page splitter for aligning extractions."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import List, Optional

import structlog

logger = structlog.get_logger()


@dataclass
class SplitResult:
    """Result of page splitting."""
    pages: list[str]
    method: str  # "markers" | "formfeed" | "reference_aligned" | "heuristic"
    confidence: float  # 0.0 - 1.0


class PageSplitter:
    """Split full extraction into per-page chunks using multiple strategies."""

    # Common page marker patterns
    PAGE_MARKER_PATTERNS = [
        r"(?:^|\n)---+\s*Page\s*(\d+)\s*---+",  # --- Page 1 ---
        r"(?:^|\n)##\s*Page\s*(\d+)",            # ## Page 1
        r"(?:^|\n)\[Page\s*(\d+)\]",              # [Page 1]
        r"(?:^|\n)Page\s+(\d+)\s*(?:\n|$)",       # Page 1 (on its own line)
        r"\x0c",                                   # Form feed character
    ]

    def __init__(self, reference_pages: Optional[list[str]] = None):
        """
        Initialize page splitter.

        Args:
            reference_pages: Optional list of reference texts per page for alignment
        """
        self.reference_pages = reference_pages

    def split(self, full_text: str, expected_pages: Optional[int] = None) -> SplitResult:
        """
        Split full extraction into per-page chunks.

        Args:
            full_text: Complete extracted text
            expected_pages: Expected number of pages (from PDF metadata)

        Returns:
            SplitResult with pages, method used, and confidence
        """
        if not full_text:
            return SplitResult(pages=[], method="empty", confidence=1.0)

        # Strategy 1: Look for explicit page markers
        result = self._split_by_markers(full_text)
        if result and self._is_valid_split(result.pages, expected_pages):
            logger.debug("Split by markers", pages=len(result.pages))
            return result

        # Strategy 2: Use form feeds / page breaks
        result = self._split_by_formfeed(full_text)
        if result and self._is_valid_split(result.pages, expected_pages):
            logger.debug("Split by formfeed", pages=len(result.pages))
            return result

        # Strategy 3: Use reference alignment
        if self.reference_pages:
            result = self._split_by_reference_alignment(full_text)
            if result and self._is_valid_split(result.pages, expected_pages):
                logger.debug("Split by reference alignment", pages=len(result.pages))
                return result

        # Strategy 4: Heuristic splitting based on expected page count
        if expected_pages and expected_pages > 1:
            result = self._split_by_heuristics(full_text, expected_pages)
            logger.debug("Split by heuristics", pages=len(result.pages))
            return result

        # Fallback: return as single page
        logger.debug("No splitting applied, treating as single page")
        return SplitResult(
            pages=[full_text],
            method="none",
            confidence=0.5 if expected_pages and expected_pages > 1 else 1.0,
        )

    def _has_page_markers(self, text: str) -> bool:
        """Check if text contains page markers."""
        for pattern in self.PAGE_MARKER_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        return False

    def _split_by_markers(self, text: str) -> Optional[SplitResult]:
        """Split text by page markers."""
        # Try each pattern
        for pattern in self.PAGE_MARKER_PATTERNS:
            if pattern == r"\x0c":
                continue  # Handle formfeed separately

            matches = list(re.finditer(pattern, text, re.IGNORECASE))
            if matches:
                pages = []
                last_end = 0

                for match in matches:
                    # Text before marker
                    if match.start() > last_end:
                        content = text[last_end:match.start()].strip()
                        if content:
                            pages.append(content)
                    last_end = match.end()

                # Text after last marker
                if last_end < len(text):
                    content = text[last_end:].strip()
                    if content:
                        pages.append(content)

                if len(pages) > 1:
                    return SplitResult(
                        pages=pages,
                        method="markers",
                        confidence=0.9,
                    )

        return None

    def _split_by_formfeed(self, text: str) -> Optional[SplitResult]:
        """Split text by form feed characters."""
        if "\f" not in text:
            return None

        pages = [p.strip() for p in text.split("\f") if p.strip()]

        if len(pages) > 1:
            return SplitResult(
                pages=pages,
                method="formfeed",
                confidence=0.95,
            )

        return None

    def _split_by_reference_alignment(self, full_text: str) -> Optional[SplitResult]:
        """Split using fuzzy matching against reference pages."""
        if not self.reference_pages:
            return None

        pages: list[str] = []
        remaining_text = full_text
        total_confidence = 0.0

        for i, ref_page in enumerate(self.reference_pages):
            # Find unique anchors in reference page
            anchors = self._find_anchors(ref_page)

            if not anchors:
                # Can't find good anchors, use approximate position
                approx_len = len(full_text) // len(self.reference_pages)
                pages.append(remaining_text[:approx_len])
                remaining_text = remaining_text[approx_len:]
                continue

            # Find best match position for next page boundary
            best_pos = self._find_best_anchor_position(remaining_text, anchors, i)

            if best_pos is not None:
                pages.append(remaining_text[:best_pos].strip())
                remaining_text = remaining_text[best_pos:].strip()
                total_confidence += 0.8
            else:
                # Fallback to approximate position
                approx_len = len(remaining_text) // (len(self.reference_pages) - i)
                pages.append(remaining_text[:approx_len])
                remaining_text = remaining_text[approx_len:]
                total_confidence += 0.4

        # Add any remaining text to last page
        if remaining_text:
            if pages:
                pages[-1] += "\n" + remaining_text
            else:
                pages.append(remaining_text)

        if len(pages) == len(self.reference_pages):
            avg_confidence = total_confidence / len(self.reference_pages)
            return SplitResult(
                pages=pages,
                method="reference_aligned",
                confidence=avg_confidence,
            )

        return None

    def _find_anchors(self, text: str, num_anchors: int = 3) -> list[str]:
        """Find unique text anchors in a page."""
        # Extract sentences or phrases
        sentences = re.split(r"[.!?]\s+", text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

        # Return first few as anchors
        return sentences[:num_anchors]

    def _find_best_anchor_position(
        self,
        text: str,
        anchors: list[str],
        page_index: int,
    ) -> Optional[int]:
        """Find the best position in text where next page boundary should be."""
        positions: list[int] = []

        for anchor in anchors:
            # Use fuzzy matching to find anchor
            matcher = difflib.SequenceMatcher(None, anchor.lower(), text.lower())
            matches = matcher.get_matching_blocks()

            for match in matches:
                if match.size > len(anchor) * 0.7:  # 70% match threshold
                    positions.append(match.b)

        if positions:
            # Return median position
            positions.sort()
            return positions[len(positions) // 2]

        return None

    def _split_by_heuristics(self, text: str, expected_pages: int) -> SplitResult:
        """Split text into approximately equal parts based on expected page count."""
        # Try to split at paragraph boundaries
        paragraphs = re.split(r"\n\s*\n", text)

        if len(paragraphs) >= expected_pages:
            # Distribute paragraphs across pages
            paras_per_page = len(paragraphs) / expected_pages
            pages = []
            current_page: list[str] = []
            current_count = 0.0

            for para in paragraphs:
                current_page.append(para)
                current_count += 1

                if current_count >= paras_per_page and len(pages) < expected_pages - 1:
                    pages.append("\n\n".join(current_page))
                    current_page = []
                    current_count = 0.0

            # Add remaining to last page
            if current_page:
                pages.append("\n\n".join(current_page))

            return SplitResult(
                pages=pages,
                method="heuristic",
                confidence=0.6,
            )

        # Fallback: split by character count
        chars_per_page = len(text) // expected_pages
        pages = []

        for i in range(expected_pages):
            start = i * chars_per_page
            end = start + chars_per_page if i < expected_pages - 1 else len(text)

            # Adjust to avoid splitting mid-word
            if end < len(text):
                while end < len(text) and not text[end].isspace():
                    end += 1

            pages.append(text[start:end].strip())

        return SplitResult(
            pages=pages,
            method="heuristic",
            confidence=0.4,
        )

    def _is_valid_split(self, pages: list[str], expected: Optional[int]) -> bool:
        """Check if split result is valid."""
        if not pages:
            return False

        if expected is not None:
            # Allow some tolerance
            tolerance = max(2, expected // 10)
            if abs(len(pages) - expected) > tolerance:
                return False

        return True
