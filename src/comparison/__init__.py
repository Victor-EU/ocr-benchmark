"""
Multi-Objective OCR Benchmark - Rule-Based Evaluation System

This package provides comprehensive, deterministic evaluation of OCR extractors
across three independent objectives:

1. Text Content (text_scorer.py)
   - Measures raw information extraction
   - Ignores formatting differences
   - Uses word/character level metrics

2. Table Extraction (table_scorer.py)
   - Measures table detection and accuracy
   - Uses structure and content matching
   - Employs Hungarian algorithm for optimal table pairing

3. Structure/Layout (structure_scorer.py)
   - Measures formatting preservation
   - Counts headings, lists, figures
   - Evaluates paragraph structure

Also includes legacy reference benchmark components.
"""

# Legacy reference benchmark (LLM-based)
from .metrics import TextMetrics, TableMetrics, compute_text_metrics, compute_table_metrics
from .reference_judge import ReferenceJudge
from .reference_scorer import ReferenceScorer

# New rule-based components
from .normalizer import (
    normalize_to_pure_content,
    normalize_for_comparison,
    normalize_number,
    NormalizedText,
)

from .text_scorer import (
    TextContentScorer,
    TextContentScore,
    PageTextScore,
    DocumentTextScore,
    compute_text_content_score,
)

from .table_matcher import (
    TableData,
    TableMatch,
    TableMatchResult,
    match_tables,
    compute_table_similarity,
)

from .table_scorer import (
    TableExtractionScorer,
    TableExtractionScore,
    PageTableScore,
    DocumentTableScore,
)

from .structure_scorer import (
    StructureScorer,
    StructureScore,
    PageStructureScore,
    DocumentStructureScore,
)

from .multi_objective_benchmark import (
    MultiObjectiveBenchmark,
    ExtractorBenchmarkResult,
    BenchmarkComparison,
    run_benchmark,
)

__all__ = [
    # Legacy
    "TextMetrics",
    "TableMetrics",
    "compute_text_metrics",
    "compute_table_metrics",
    "ReferenceJudge",
    "ReferenceScorer",

    # Normalizer
    'normalize_to_pure_content',
    'normalize_for_comparison',
    'normalize_number',
    'NormalizedText',

    # Text Scorer
    'TextContentScorer',
    'TextContentScore',
    'PageTextScore',
    'DocumentTextScore',
    'compute_text_content_score',

    # Table Matcher
    'TableData',
    'TableMatch',
    'TableMatchResult',
    'match_tables',
    'compute_table_similarity',

    # Table Scorer
    'TableExtractionScorer',
    'TableExtractionScore',
    'PageTableScore',
    'DocumentTableScore',

    # Structure Scorer
    'StructureScorer',
    'StructureScore',
    'PageStructureScore',
    'DocumentStructureScore',

    # Main Benchmark
    'MultiObjectiveBenchmark',
    'ExtractorBenchmarkResult',
    'BenchmarkComparison',
    'run_benchmark',
]
