"""Report generator for benchmark results."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import structlog
from jinja2 import Environment, FileSystemLoader, select_autoescape

from ..models.scores import BenchmarkResults, ExtractorScore
from ..models.extraction import FullExtractionResult

logger = structlog.get_logger()


class ReportGenerator:
    """Generate HTML and JSON reports from benchmark results."""

    def __init__(
        self,
        output_dir: Path,
        templates_dir: Optional[Path] = None,
    ):
        """
        Initialize report generator.

        Args:
            output_dir: Directory to write reports
            templates_dir: Optional custom templates directory
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Setup Jinja2 environment
        if templates_dir is None:
            templates_dir = Path(__file__).parent / "templates"

        self.env = Environment(
            loader=FileSystemLoader(str(templates_dir)),
            autoescape=select_autoescape(["html", "xml"]),
        )

        # Register custom filters
        self.env.filters["format_score"] = self._format_score
        self.env.filters["format_cost"] = self._format_cost
        self.env.filters["format_time"] = self._format_time
        self.env.filters["format_percent"] = self._format_percent

    def _format_score(self, score: float) -> str:
        """Format a score for display."""
        return f"{score:.2f}"

    def _format_cost(self, cost: float) -> str:
        """Format a cost for display."""
        if cost < 0.01:
            return f"${cost:.4f}"
        return f"${cost:.2f}"

    def _format_time(self, ms: float) -> str:
        """Format time in milliseconds for display."""
        if ms < 1000:
            return f"{ms:.0f}ms"
        elif ms < 60000:
            return f"{ms/1000:.1f}s"
        else:
            return f"{ms/60000:.1f}min"

    def _format_percent(self, value: float) -> str:
        """Format a percentage."""
        return f"{value * 100:.1f}%"

    def generate(
        self,
        results: BenchmarkResults,
        extractions: Optional[dict[str, FullExtractionResult]] = None,
        sample_pages: Optional[list[int]] = None,
    ) -> Path:
        """
        Generate full HTML report.

        Args:
            results: Benchmark results to report
            extractions: Optional extraction results for sample comparisons
            sample_pages: Pages to include in sample comparisons

        Returns:
            Path to generated report
        """
        logger.info("Generating report", run_id=results.run_id)

        # Prepare template data
        template_data = self._prepare_template_data(results)

        # Add sample comparisons if available
        if extractions and sample_pages:
            template_data["sample_comparisons"] = self._prepare_sample_comparisons(
                extractions, sample_pages
            )

        # Render HTML
        try:
            template = self.env.get_template("report.html")
            html_content = template.render(**template_data)
        except Exception as e:
            logger.warning("Template rendering failed, using fallback", error=str(e))
            html_content = self._generate_fallback_html(results)

        # Write HTML report
        report_path = self.output_dir / "report.html"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        # Write JSON report
        json_path = self.output_dir / "report.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results.to_dict(), f, indent=2, ensure_ascii=False)

        # Write final rankings
        rankings_path = self.output_dir / "final_rankings.json"
        rankings_data = [
            {
                "rank": s.rank,
                "extractor_id": s.extractor_id,
                "extractor_name": s.extractor_name,
                "score": s.normalized_score,
                "final_score": s.final_score,
            }
            for s in results.rankings
        ]
        with open(rankings_path, "w") as f:
            json.dump(rankings_data, f, indent=2)

        # Export per-page metrics CSV
        self._export_per_page_metrics_csv(results)

        logger.info("Report generated", path=str(report_path))
        return report_path

    def _export_per_page_metrics_csv(self, results: BenchmarkResults) -> None:
        """Export per-page timing and cost metrics to CSV."""
        csv_path = self.output_dir / "per_page_metrics.csv"

        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("extractor_id,extractor_name,page_number,score,extraction_time_ms,estimated_cost_usd\n")

            for score in results.rankings:
                for page_score in score.page_scores:
                    f.write(
                        f"{score.extractor_id},{score.extractor_name},{page_score.page_number},"
                        f"{page_score.overall_score:.4f},{page_score.extraction_time_ms:.2f},"
                        f"{page_score.estimated_cost_usd:.6f}\n"
                    )

        logger.info("Per-page metrics exported", path=str(csv_path))

    def _prepare_template_data(self, results: BenchmarkResults) -> dict[str, Any]:
        """Prepare data for template rendering."""
        # Get winner
        winner = results.get_winner()

        # Prepare dimension data for charts
        dimensions = []
        if results.rankings:
            first_score = results.rankings[0]
            for breakdown in first_score.dimension_breakdown:
                dimensions.append({
                    "name": breakdown.dimension.replace("_", " ").title(),
                    "weight": breakdown.weight,
                })

        # Prepare extractor comparison data
        extractors_data = []
        for score in results.rankings:
            # Calculate per-page statistics
            page_times = [p.extraction_time_ms for p in score.page_scores if p.extraction_time_ms > 0]
            page_costs = [p.estimated_cost_usd for p in score.page_scores if p.estimated_cost_usd > 0]

            avg_time_per_page = sum(page_times) / len(page_times) if page_times else 0
            avg_cost_per_page = sum(page_costs) / len(page_costs) if page_costs else 0
            total_per_page_cost = sum(page_costs) if page_costs else score.estimated_cost_usd

            extractor_data = {
                "id": score.extractor_id,
                "name": score.extractor_name,
                "rank": score.rank,
                "score": score.normalized_score,
                "dimensions": {},
                "cost": score.estimated_cost_usd,
                "time": score.processing_time_ms,
                "success_rate": score.success_rate,
                # Per-page metrics
                "avg_time_per_page_ms": avg_time_per_page,
                "avg_cost_per_page": avg_cost_per_page,
                "total_per_page_cost": total_per_page_cost,
                "pages_with_metrics": len(page_times),
            }

            for breakdown in score.dimension_breakdown:
                extractor_data["dimensions"][breakdown.dimension] = breakdown.raw_score

            extractors_data.append(extractor_data)

        return {
            "results": results,
            "winner": winner,
            "dimensions": dimensions,
            "extractors": extractors_data,
            "generated_at": datetime.now().isoformat(),
            "total_extractors": len(results.rankings),
        }

    def _prepare_sample_comparisons(
        self,
        extractions: dict[str, FullExtractionResult],
        sample_pages: list[int],
    ) -> list[dict]:
        """Prepare sample comparison data."""
        comparisons = []

        for page_num in sample_pages:
            page_comparison = {
                "page_number": page_num,
                "extractions": [],
            }

            for extractor_id, extraction in extractions.items():
                if extraction.pages and page_num <= len(extraction.pages):
                    page = extraction.pages[page_num - 1]
                    page_comparison["extractions"].append({
                        "extractor_id": extractor_id,
                        "extractor_name": extraction.extractor_name,
                        "text": page.text[:500] + "..." if len(page.text) > 500 else page.text,
                        "word_count": page.word_count,
                        "extraction_time_ms": page.extraction_time_ms,
                        "estimated_cost_usd": page.estimated_cost_usd,
                    })

            if page_comparison["extractions"]:
                comparisons.append(page_comparison)

        return comparisons

    def _generate_fallback_html(self, results: BenchmarkResults) -> str:
        """Generate a simple fallback HTML report."""
        winner = results.get_winner()

        rows = ""
        for score in results.rankings:
            # Calculate per-page metrics
            page_times = [p.extraction_time_ms for p in score.page_scores if p.extraction_time_ms > 0]
            page_costs = [p.estimated_cost_usd for p in score.page_scores if p.estimated_cost_usd > 0]

            avg_time_per_page = sum(page_times) / len(page_times) if page_times else score.processing_time_ms / max(len(score.page_scores), 1)
            avg_cost_per_page = sum(page_costs) / len(page_costs) if page_costs else score.estimated_cost_usd / max(len(score.page_scores), 1)

            rows += f"""
            <tr>
                <td>{score.rank}</td>
                <td>{score.extractor_name}</td>
                <td>{score.normalized_score:.1f}</td>
                <td>${score.estimated_cost_usd:.4f}</td>
                <td>{score.processing_time_ms/1000:.1f}s</td>
                <td>{avg_time_per_page:.0f}ms</td>
                <td>${avg_cost_per_page:.5f}</td>
            </tr>
            """

        return f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>OCR Benchmark Results - {results.run_id}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 20px;
        }}
        .winner {{
            background: #fff;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
            border-left: 4px solid #667eea;
        }}
        table {{
            width: 100%;
            background: white;
            border-collapse: collapse;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        th, td {{
            padding: 15px;
            text-align: left;
            border-bottom: 1px solid #eee;
        }}
        th {{
            background: #667eea;
            color: white;
        }}
        tr:hover {{
            background: #f8f9fa;
        }}
        .meta {{
            color: #666;
            font-size: 0.9em;
            margin-top: 20px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>{results.benchmark_name}</h1>
        <p>Run ID: {results.run_id} | Document: {results.document_name}</p>
    </div>

    <div class="winner">
        <h2>Winner: {winner.extractor_name if winner else 'N/A'}</h2>
        <p>Score: {winner.normalized_score:.1f}/100 | Cost: ${winner.estimated_cost_usd:.4f}</p>
    </div>

    <h2>Rankings</h2>
    <table>
        <thead>
            <tr>
                <th>Rank</th>
                <th>Extractor</th>
                <th>Score</th>
                <th>Total Cost</th>
                <th>Total Time</th>
                <th>Avg Time/Page</th>
                <th>Avg Cost/Page</th>
            </tr>
        </thead>
        <tbody>
            {rows}
        </tbody>
    </table>

    <div class="meta">
        <p>Total Pages: {results.total_pages} | Extractors: {results.extractors_evaluated}</p>
        <p>Total Cost: ${results.total_cost_usd:.2f} | Runtime: {results.total_runtime_seconds:.0f}s</p>
        <p>Judge Agreement: {results.judge_agreement_score:.2f}</p>
    </div>
</body>
</html>
"""
