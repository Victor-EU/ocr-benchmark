"""Page alignment verification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import structlog

from ..models.extraction import FullExtractionResult
from ..blinding.anonymizer import AnonymizedExtraction
from ..errors import PageAlignmentError

logger = structlog.get_logger()


@dataclass
class AlignmentResult:
    """Result of page alignment verification."""
    is_aligned: bool
    expected_pages: int
    extractor_pages: dict[str, int]  # extractor_id -> page count
    misaligned_extractors: list[str]
    warnings: list[str]


class PageAligner:
    """Verify that all extractors have consistent page alignment."""

    def __init__(self, expected_pages: int, tolerance: int = 0):
        """
        Initialize page aligner.

        Args:
            expected_pages: Expected number of pages from PDF metadata
            tolerance: Allowed deviation from expected page count
        """
        self.expected_pages = expected_pages
        self.tolerance = tolerance

    def verify_extractions(
        self,
        extractions: dict[str, FullExtractionResult],
    ) -> AlignmentResult:
        """
        Verify page alignment across all extractions.

        Args:
            extractions: Dict mapping extractor_id to extraction result

        Returns:
            AlignmentResult with verification details
        """
        extractor_pages: dict[str, int] = {}
        misaligned: list[str] = []
        warnings: list[str] = []

        for extractor_id, extraction in extractions.items():
            page_count = len(extraction.pages) if extraction.pages else 1
            extractor_pages[extractor_id] = page_count

            diff = abs(page_count - self.expected_pages)
            if diff > self.tolerance:
                misaligned.append(extractor_id)
                warnings.append(
                    f"{extractor_id}: {page_count} pages vs expected {self.expected_pages}"
                )
                logger.warning(
                    "Page count mismatch",
                    extractor_id=extractor_id,
                    actual=page_count,
                    expected=self.expected_pages,
                    confidence=extraction.page_alignment_confidence,
                )

        is_aligned = len(misaligned) == 0

        return AlignmentResult(
            is_aligned=is_aligned,
            expected_pages=self.expected_pages,
            extractor_pages=extractor_pages,
            misaligned_extractors=misaligned,
            warnings=warnings,
        )

    def verify_anonymized(
        self,
        anonymized: dict[str, AnonymizedExtraction],
    ) -> AlignmentResult:
        """
        Verify page alignment across anonymized extractions.

        Args:
            anonymized: Dict mapping anon_id to anonymized extraction

        Returns:
            AlignmentResult with verification details
        """
        extractor_pages: dict[str, int] = {}
        misaligned: list[str] = []
        warnings: list[str] = []

        for anon_id, extraction in anonymized.items():
            page_count = len(extraction.pages)
            extractor_pages[anon_id] = page_count

            diff = abs(page_count - self.expected_pages)
            if diff > self.tolerance:
                misaligned.append(anon_id)
                warnings.append(
                    f"{anon_id}: {page_count} pages vs expected {self.expected_pages} "
                    f"(method: {extraction.page_alignment_method}, "
                    f"confidence: {extraction.page_alignment_confidence:.2f})"
                )

        is_aligned = len(misaligned) == 0

        return AlignmentResult(
            is_aligned=is_aligned,
            expected_pages=self.expected_pages,
            extractor_pages=extractor_pages,
            misaligned_extractors=misaligned,
            warnings=warnings,
        )

    def get_common_page_range(
        self,
        extractions: dict[str, FullExtractionResult],
    ) -> tuple[int, int]:
        """
        Get the common page range across all extractors.

        Returns:
            Tuple of (min_page, max_page) that all extractors have
        """
        if not extractions:
            return (1, self.expected_pages)

        min_pages = min(
            len(e.pages) if e.pages else 1
            for e in extractions.values()
        )

        return (1, min_pages)


def verify_page_alignment(
    extractions: dict[str, FullExtractionResult],
    expected_pages: int,
    strict: bool = False,
) -> AlignmentResult:
    """
    Convenience function to verify page alignment.

    Args:
        extractions: Dict mapping extractor_id to extraction result
        expected_pages: Expected page count
        strict: If True, raise exception on misalignment

    Returns:
        AlignmentResult

    Raises:
        PageAlignmentError: If strict=True and pages don't align
    """
    aligner = PageAligner(expected_pages)
    result = aligner.verify_extractions(extractions)

    if strict and not result.is_aligned:
        raise PageAlignmentError(
            extractor_id=result.misaligned_extractors[0],
            expected_pages=expected_pages,
            actual_pages=result.extractor_pages[result.misaligned_extractors[0]],
        )

    return result


def align_pages_to_minimum(
    extractions: dict[str, FullExtractionResult],
) -> dict[str, FullExtractionResult]:
    """
    Trim all extractions to the minimum common page count.

    This ensures fair comparison when extractors have different page counts.

    Args:
        extractions: Dict mapping extractor_id to extraction result

    Returns:
        New dict with trimmed extractions
    """
    if not extractions:
        return {}

    min_pages = min(
        len(e.pages) if e.pages else 1
        for e in extractions.values()
    )

    logger.info("Aligning to minimum page count", min_pages=min_pages)

    aligned: dict[str, FullExtractionResult] = {}

    for extractor_id, extraction in extractions.items():
        if extraction.pages and len(extraction.pages) > min_pages:
            # Create a copy with trimmed pages
            from dataclasses import replace
            aligned[extractor_id] = replace(
                extraction,
                pages=extraction.pages[:min_pages],
                total_pages=min_pages,
            )
            logger.debug(
                "Trimmed extraction",
                extractor_id=extractor_id,
                original=len(extraction.pages),
                trimmed=min_pages,
            )
        else:
            aligned[extractor_id] = extraction

    return aligned
