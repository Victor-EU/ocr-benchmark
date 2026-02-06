"""Data models for OCR Benchmark."""

from .extraction import (
    BoundingBox,
    ExtractionErrorInfo,
    FigureExtraction,
    FullExtractionResult,
    PageExtraction,
    SectionExtraction,
    TableExtraction,
)
from .judgment import DimensionScore, ExtractorJudgment, PageJudgment
from .scores import BenchmarkResults, DimensionBreakdown, ExtractorScore, PageScore
from .checkpoint import CheckpointState

__all__ = [
    # Extraction
    "BoundingBox",
    "ExtractionErrorInfo",
    "FigureExtraction",
    "FullExtractionResult",
    "PageExtraction",
    "SectionExtraction",
    "TableExtraction",
    # Judgment
    "DimensionScore",
    "ExtractorJudgment",
    "PageJudgment",
    # Scores
    "BenchmarkResults",
    "DimensionBreakdown",
    "ExtractorScore",
    "PageScore",
    # Checkpoint
    "CheckpointState",
]
