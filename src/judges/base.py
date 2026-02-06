"""Base judge abstract class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, List, Optional

from ..models.judgment import DimensionScore, PageJudgment
from ..models.extraction import PageExtraction


class BaseJudge(ABC):
    """Abstract base class for LLM judges."""

    # Judge metadata - override in subclasses
    JUDGE_ID: str = "J00"
    JUDGE_NAME: str = "Base Judge"
    PROVIDER: str = "unknown"
    MODEL: str = "unknown"

    # Cross-judge rules
    EXCLUDED_EXTRACTORS: list[str] = []  # Extractors this judge cannot evaluate
    REDUCED_WEIGHT_EXTRACTORS: list[str] = []  # Extractors with reduced weight

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        excluded_extractors: Optional[list[str]] = None,
        reduced_weight_extractors: Optional[list[str]] = None,
    ):
        """
        Initialize judge.

        Args:
            config: Judge-specific configuration
            excluded_extractors: Override excluded extractors list
            reduced_weight_extractors: Override reduced weight extractors list
        """
        self.config = config or {}

        if excluded_extractors is not None:
            self.EXCLUDED_EXTRACTORS = excluded_extractors
        if reduced_weight_extractors is not None:
            self.REDUCED_WEIGHT_EXTRACTORS = reduced_weight_extractors

    @abstractmethod
    def judge_page(
        self,
        page: PageExtraction,
        reference_image_path: Optional[Path] = None,
        anon_id: str = "",
    ) -> PageJudgment:
        """
        Judge a single page extraction.

        Args:
            page: The page extraction to evaluate
            reference_image_path: Optional path to reference image for comparison
            anon_id: Anonymous ID of the extraction

        Returns:
            PageJudgment with scores and reasoning
        """
        pass

    def can_judge(self, extractor_id: str) -> bool:
        """Check if this judge can evaluate the given extractor."""
        return extractor_id not in self.EXCLUDED_EXTRACTORS

    def get_weight(self, extractor_id: str) -> float:
        """Get the weight for this judge's evaluation of an extractor."""
        if extractor_id in self.EXCLUDED_EXTRACTORS:
            return 0.0
        if extractor_id in self.REDUCED_WEIGHT_EXTRACTORS:
            return 0.5
        return 1.0

    def _load_prompt(self) -> str:
        """Load the evaluation prompt from file."""
        prompt_path = Path(__file__).parent / "prompts" / "evaluation_prompt.md"
        if prompt_path.exists():
            with open(prompt_path, "r") as f:
                return f.read()
        return self._get_default_prompt()

    def _get_default_prompt(self) -> str:
        """Get the default evaluation prompt."""
        return """You are an expert document quality evaluator. Evaluate the OCR extraction quality.

For each dimension, provide a score and brief reasoning.

## Dimensions

1. **Text Completeness** (1-10): How much of the original text was captured?
   - 10: All text captured
   - 7-9: Minor omissions
   - 4-6: Significant missing content
   - 1-3: Major portions missing

2. **Text Accuracy** (1-10): How accurate is the extracted text?
   - 10: Perfect accuracy
   - 7-9: Minor typos or errors
   - 4-6: Noticeable errors affecting readability
   - 1-3: Severe errors or hallucinations

3. **Table Extraction** (1-10): How well were tables captured?
   - 10: Perfect structure and data
   - 7-9: Minor alignment issues
   - 4-6: Partial structure preserved
   - 1-3: Broken or unreadable tables
   - N/A: If no tables on page (use default score)

4. **Layout Understanding** (1-10): Was reading order and structure preserved?
   - 10: Perfect preservation
   - 7-9: Minor ordering issues
   - 4-6: Structure partially lost
   - 1-3: No structure preserved

5. **Structure Bonus** (0-3): Extra credit for semantic markup
   - 3: Exceptional (semantic HTML, proper headings)
   - 2: Good (sections, formatted tables)
   - 1: Basic (some formatting)
   - 0: Raw text only

Respond in JSON format."""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(id={self.JUDGE_ID}, model={self.MODEL})"
