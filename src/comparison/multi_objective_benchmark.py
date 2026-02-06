"""
Multi-Objective Benchmark - Complete Rule-Based Evaluation System

This module orchestrates three separate benchmarks:
1. Text Content (raw information extraction)
2. Table Extraction (table structure and data)
3. Structure/Layout (headings, lists, figures)

Each benchmark produces independent scores, giving insight into
extractor strengths rather than a single opaque number.

Usage:
    benchmark = MultiObjectiveBenchmark(document_profile_path)
    results = benchmark.evaluate_extractor(
        reference_pages,
        candidate_pages,
        extractor_id="E03",
        extractor_name="Docling"
    )
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
import statistics

from .text_scorer import TextContentScorer, DocumentTextScore
from .table_scorer import TableExtractionScorer, DocumentTableScore
from .structure_scorer import StructureScorer, DocumentStructureScore


@dataclass
class ExtractorBenchmarkResult:
    """Complete benchmark result for one extractor."""
    extractor_id: str
    extractor_name: str

    # Individual benchmark scores (0-100)
    text_content_score: float = 0.0
    table_extraction_score: float = 0.0
    structure_score: float = 0.0

    # Detailed results
    text_details: Optional[DocumentTextScore] = None
    table_details: Optional[DocumentTableScore] = None
    structure_details: Optional[DocumentStructureScore] = None

    # Metadata
    pages_evaluated: int = 0
    evaluation_timestamp: str = ""

    def to_dict(self) -> dict:
        return {
            'extractor_id': self.extractor_id,
            'extractor_name': self.extractor_name,
            'text_content_score': self.text_content_score,
            'table_extraction_score': self.table_extraction_score,
            'structure_score': self.structure_score,
            'text_details': self.text_details.to_dict() if self.text_details else None,
            'table_details': self.table_details.to_dict() if self.table_details else None,
            'structure_details': self.structure_details.to_dict() if self.structure_details else None,
            'pages_evaluated': self.pages_evaluated,
            'evaluation_timestamp': self.evaluation_timestamp,
        }

    def summary(self) -> str:
        """Generate human-readable summary."""
        return f"""
{self.extractor_name} ({self.extractor_id})
════════════════════════════════════════════════
  Text Content:     {self.text_content_score:.1f}/100
  Table Extraction: {self.table_extraction_score:.1f}/100
  Structure:        {self.structure_score:.1f}/100
════════════════════════════════════════════════
  Pages Evaluated:  {self.pages_evaluated}
"""


@dataclass
class BenchmarkComparison:
    """Comparison of all extractors across benchmarks."""
    document_name: str
    reference_extractor: str

    # Rankings by each benchmark
    text_ranking: List[tuple]  # [(extractor_id, score), ...]
    table_ranking: List[tuple]
    structure_ranking: List[tuple]

    # All results
    results: Dict[str, ExtractorBenchmarkResult] = field(default_factory=dict)

    # Metadata
    total_pages: int = 0
    evaluation_timestamp: str = ""

    def to_dict(self) -> dict:
        return {
            'document_name': self.document_name,
            'reference_extractor': self.reference_extractor,
            'text_ranking': self.text_ranking,
            'table_ranking': self.table_ranking,
            'structure_ranking': self.structure_ranking,
            'results': {k: v.to_dict() for k, v in self.results.items()},
            'total_pages': self.total_pages,
            'evaluation_timestamp': self.evaluation_timestamp,
        }

    def summary_table(self) -> str:
        """Generate comparison table."""
        lines = [
            "Multi-Objective Benchmark Results",
            "═" * 70,
            "",
            f"Document: {self.document_name}",
            f"Reference: {self.reference_extractor}",
            f"Pages: {self.total_pages}",
            "",
            "┌─────────────┬──────────────┬─────────────┬───────────┐",
            "│ Extractor   │ Text Content │ Tables      │ Structure │",
            "├─────────────┼──────────────┼─────────────┼───────────┤",
        ]

        for ext_id in sorted(self.results.keys()):
            r = self.results[ext_id]
            lines.append(
                f"│ {r.extractor_name[:11]:11} │ {r.text_content_score:10.1f}  │"
                f" {r.table_extraction_score:9.1f}  │ {r.structure_score:7.1f}  │"
            )

        lines.append("└─────────────┴──────────────┴─────────────┴───────────┘")
        lines.append("")
        lines.append("Rankings:")
        lines.append(f"  Best Text:      {self.text_ranking[0][0] if self.text_ranking else 'N/A'}")
        lines.append(f"  Best Tables:    {self.table_ranking[0][0] if self.table_ranking else 'N/A'}")
        lines.append(f"  Best Structure: {self.structure_ranking[0][0] if self.structure_ranking else 'N/A'}")

        return "\n".join(lines)


class MultiObjectiveBenchmark:
    """
    Orchestrates multi-objective evaluation of OCR extractors.

    This benchmark produces THREE separate scores instead of one:
    1. Text Content Score - How much information was captured
    2. Table Extraction Score - How well tables were extracted
    3. Structure Score - How well formatting was preserved

    This gives clear insight into extractor strengths/weaknesses.
    """

    def __init__(
        self,
        document_profile_path: Optional[Path] = None,
        use_complexity_weights: bool = True,
    ):
        """
        Initialize benchmark.

        Args:
            document_profile_path: Path to document_profile.json from analysis
            use_complexity_weights: Whether to weight by page complexity
        """
        self.document_profile = None
        self.complexity_weights: Dict[int, float] = {}

        if document_profile_path:
            self._load_profile(document_profile_path)

        self.use_complexity_weights = use_complexity_weights

        # Initialize scorers
        self.text_scorer = TextContentScorer()
        self.table_scorer = TableExtractionScorer()
        self.structure_scorer = StructureScorer()

    def _load_profile(self, profile_path: Path) -> None:
        """Load document profile for complexity weighting."""
        with open(profile_path, 'r') as f:
            self.document_profile = json.load(f)

        # Extract complexity weights
        if 'pages' in self.document_profile:
            for page in self.document_profile['pages']:
                page_num = page['page_number']
                # Normalize complexity to 0.5-2.0 range
                raw_complexity = page.get('complexity_score', 50)
                # Higher complexity = higher weight
                weight = 0.5 + (raw_complexity / 100) * 1.5
                self.complexity_weights[page_num] = weight

    def evaluate_extractor(
        self,
        reference_pages: Dict[int, str],
        candidate_pages: Dict[int, str],
        extractor_id: str,
        extractor_name: str,
    ) -> ExtractorBenchmarkResult:
        """
        Evaluate a single extractor against reference.

        Args:
            reference_pages: Dict of page_number -> text (reference/ground truth)
            candidate_pages: Dict of page_number -> text (to evaluate)
            extractor_id: Extractor identifier (e.g., "E03")
            extractor_name: Human-readable name (e.g., "Docling")

        Returns:
            ExtractorBenchmarkResult with all three benchmark scores
        """
        weights = self.complexity_weights if self.use_complexity_weights else None

        # Run text content benchmark
        text_result = self.text_scorer.score_document(
            reference_pages,
            candidate_pages,
            complexity_weights=weights,
            extractor_id=extractor_id,
            extractor_name=extractor_name,
        )

        # Run table extraction benchmark
        table_result = self.table_scorer.score_document(
            reference_pages,
            candidate_pages,
            complexity_weights=weights,
            extractor_id=extractor_id,
            extractor_name=extractor_name,
        )

        # Run structure benchmark
        structure_result = self.structure_scorer.score_document(
            reference_pages,
            candidate_pages,
            complexity_weights=weights,
            extractor_id=extractor_id,
            extractor_name=extractor_name,
        )

        return ExtractorBenchmarkResult(
            extractor_id=extractor_id,
            extractor_name=extractor_name,
            text_content_score=text_result.weighted_mean_score if self.use_complexity_weights else text_result.mean_score,
            table_extraction_score=table_result.weighted_mean_score if self.use_complexity_weights else table_result.mean_score,
            structure_score=structure_result.weighted_mean_score if self.use_complexity_weights else structure_result.mean_score,
            text_details=text_result,
            table_details=table_result,
            structure_details=structure_result,
            pages_evaluated=len(reference_pages),
            evaluation_timestamp=datetime.now().isoformat(),
        )

    def compare_extractors(
        self,
        reference_pages: Dict[int, str],
        candidate_extractions: Dict[str, Dict[int, str]],
        extractor_names: Dict[str, str],
        document_name: str = "document",
        reference_extractor: str = "E06",
    ) -> BenchmarkComparison:
        """
        Compare multiple extractors against reference.

        Args:
            reference_pages: Reference extraction (ground truth)
            candidate_extractions: Dict of extractor_id -> {page_num -> text}
            extractor_names: Dict of extractor_id -> name
            document_name: Document identifier
            reference_extractor: ID of reference extractor

        Returns:
            BenchmarkComparison with rankings and all results
        """
        results: Dict[str, ExtractorBenchmarkResult] = {}

        for ext_id, pages in candidate_extractions.items():
            ext_name = extractor_names.get(ext_id, ext_id)

            result = self.evaluate_extractor(
                reference_pages,
                pages,
                extractor_id=ext_id,
                extractor_name=ext_name,
            )
            results[ext_id] = result

        # Build rankings
        text_ranking = sorted(
            [(r.extractor_id, r.text_content_score) for r in results.values()],
            key=lambda x: -x[1]
        )
        table_ranking = sorted(
            [(r.extractor_id, r.table_extraction_score) for r in results.values()],
            key=lambda x: -x[1]
        )
        structure_ranking = sorted(
            [(r.extractor_id, r.structure_score) for r in results.values()],
            key=lambda x: -x[1]
        )

        return BenchmarkComparison(
            document_name=document_name,
            reference_extractor=reference_extractor,
            text_ranking=text_ranking,
            table_ranking=table_ranking,
            structure_ranking=structure_ranking,
            results=results,
            total_pages=len(reference_pages),
            evaluation_timestamp=datetime.now().isoformat(),
        )

    def generate_report(
        self,
        comparison: BenchmarkComparison,
        output_path: Path,
    ) -> str:
        """
        Generate markdown report from comparison.

        Args:
            comparison: BenchmarkComparison result
            output_path: Where to save the report

        Returns:
            Report content
        """
        lines = [
            "# Multi-Objective OCR Benchmark Results",
            "",
            f"**Document**: {comparison.document_name}",
            f"**Reference**: {comparison.reference_extractor}",
            f"**Pages Evaluated**: {comparison.total_pages}",
            f"**Timestamp**: {comparison.evaluation_timestamp}",
            "",
            "---",
            "",
            "## Summary",
            "",
            "| Extractor | Text Content | Tables | Structure |",
            "|-----------|--------------|--------|-----------|",
        ]

        for ext_id in sorted(comparison.results.keys()):
            r = comparison.results[ext_id]
            lines.append(
                f"| {r.extractor_name} | {r.text_content_score:.1f} | "
                f"{r.table_extraction_score:.1f} | {r.structure_score:.1f} |"
            )

        lines.extend([
            "",
            "## Rankings",
            "",
            "### Best for Text Content",
            "",
        ])
        for i, (ext_id, score) in enumerate(comparison.text_ranking[:5], 1):
            name = comparison.results[ext_id].extractor_name
            lines.append(f"{i}. **{name}** ({score:.1f})")

        lines.extend([
            "",
            "### Best for Table Extraction",
            "",
        ])
        for i, (ext_id, score) in enumerate(comparison.table_ranking[:5], 1):
            name = comparison.results[ext_id].extractor_name
            lines.append(f"{i}. **{name}** ({score:.1f})")

        lines.extend([
            "",
            "### Best for Structure Preservation",
            "",
        ])
        for i, (ext_id, score) in enumerate(comparison.structure_ranking[:5], 1):
            name = comparison.results[ext_id].extractor_name
            lines.append(f"{i}. **{name}** ({score:.1f})")

        lines.extend([
            "",
            "---",
            "",
            "## Use Case Recommendations",
            "",
        ])

        if comparison.text_ranking:
            best_text = comparison.results[comparison.text_ranking[0][0]].extractor_name
            lines.append(f"- **Text Search / RAG**: Use **{best_text}** (best raw content extraction)")

        if comparison.table_ranking:
            best_table = comparison.results[comparison.table_ranking[0][0]].extractor_name
            lines.append(f"- **Data Extraction**: Use **{best_table}** (best table extraction)")

        if comparison.structure_ranking:
            best_structure = comparison.results[comparison.structure_ranking[0][0]].extractor_name
            lines.append(f"- **Document Rendering**: Use **{best_structure}** (best structure preservation)")

        lines.extend([
            "",
            "---",
            "",
            "## Methodology",
            "",
            "This benchmark uses three independent, rule-based metrics:",
            "",
            "1. **Text Content** (0-100): Measures information capture",
            "   - Word recall and precision",
            "   - Sequence similarity (word order)",
            "   - Character-level coverage",
            "",
            "2. **Table Extraction** (0-100): Measures table accuracy",
            "   - Table detection rate",
            "   - Structure accuracy (rows/columns)",
            "   - Cell content accuracy",
            "",
            "3. **Structure** (0-100): Measures formatting preservation",
            "   - Heading detection",
            "   - List preservation",
            "   - Figure/image markers",
            "",
            "Scores are weighted by page complexity to ensure challenging",
            "pages (many tables, complex layout) count more than simple pages.",
            "",
            "---",
            "",
            "*Generated by Multi-Objective OCR Benchmark System*",
        ])

        report = "\n".join(lines)

        # Save
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(report)

        return report


def run_benchmark(
    reference_dir: Path,
    candidate_dirs: Dict[str, Path],
    extractor_names: Dict[str, str],
    output_dir: Path,
    document_profile_path: Optional[Path] = None,
) -> BenchmarkComparison:
    """
    Convenience function to run full benchmark.

    Args:
        reference_dir: Directory with reference page JSONs
        candidate_dirs: Dict of extractor_id -> directory with page JSONs
        extractor_names: Dict of extractor_id -> name
        output_dir: Where to save results
        document_profile_path: Optional path to document profile

    Returns:
        BenchmarkComparison
    """
    # Load reference pages
    reference_pages = _load_pages_from_dir(reference_dir)

    # Load candidate pages
    candidate_extractions = {}
    for ext_id, ext_dir in candidate_dirs.items():
        candidate_extractions[ext_id] = _load_pages_from_dir(ext_dir)

    # Run benchmark
    benchmark = MultiObjectiveBenchmark(document_profile_path)
    comparison = benchmark.compare_extractors(
        reference_pages,
        candidate_extractions,
        extractor_names,
    )

    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save JSON
    with open(output_dir / "benchmark_results.json", 'w') as f:
        json.dump(comparison.to_dict(), f, indent=2)

    # Save report
    benchmark.generate_report(comparison, output_dir / "benchmark_report.md")

    return comparison


def _load_pages_from_dir(pages_dir: Path) -> Dict[int, str]:
    """Load page content from directory of JSON files."""
    pages = {}

    for page_file in sorted(pages_dir.glob("page_*.json")):
        try:
            with open(page_file, 'r') as f:
                data = json.load(f)

            page_num = data.get('page_number', 0)
            # Try markdown first, then text
            content = data.get('markdown') or data.get('text') or ""

            if page_num > 0:
                pages[page_num] = content
        except Exception:
            continue

    return pages
