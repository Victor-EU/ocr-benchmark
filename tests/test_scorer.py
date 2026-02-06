"""Tests for scorer."""

import pytest
from pathlib import Path
from unittest.mock import Mock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.aggregation.scorer import CrossJudgeScorer
from src.models.judgment import DimensionScore, PageJudgment, ExtractorJudgment
from src.models.scores import PageScore, ExtractorScore


class TestCrossJudgeScorer:
    """Tests for CrossJudgeScorer."""

    @pytest.fixture
    def mock_config(self):
        """Create mock config."""
        config = Mock()
        config.benchmark.name = "Test Benchmark"
        config.benchmark.version = "1.0.0"
        config.document.source_pdf = "test.pdf"

        # Evaluation dimensions
        config.evaluation.dimensions = {
            "text_completeness": Mock(weight=0.25, scale=(1, 10), na_value=None),
            "text_accuracy": Mock(weight=0.25, scale=(1, 10), na_value=None),
            "table_extraction": Mock(weight=0.20, scale=(1, 10), na_value=7),
            "layout_understanding": Mock(weight=0.20, scale=(1, 10), na_value=None),
            "structure_bonus": Mock(weight=0.10, scale=(0, 3), na_value=None),
        }

        # Judges config
        config.judges = {
            "J01_gpt": Mock(
                excluded_extractors=["E07"],
                reduced_weight_extractors=[],
            ),
            "J02_gemini": Mock(
                excluded_extractors=["E09"],
                reduced_weight_extractors=["E08"],
            ),
        }

        config.extractors = {
            "E01_pymupdf": Mock(),
            "E07_gpt": Mock(),
            "E08_gemini_flash": Mock(),
            "E09_gemini_pro": Mock(),
        }

        config.get_extractor_id = lambda k: k.split("_")[0]

        return config

    def test_scorer_builds_weights(self, mock_config):
        """Scorer builds correct judge weights."""
        scorer = CrossJudgeScorer(mock_config)

        # E07 excluded from J01
        assert scorer.get_judge_weight("J01", "E07") == 0.0

        # E09 excluded from J02
        assert scorer.get_judge_weight("J02", "E09") == 0.0

        # E08 reduced in J02
        assert scorer.get_judge_weight("J02", "E08") == 0.5

        # Normal extractors get full weight
        assert scorer.get_judge_weight("J01", "E01") == 1.0
        assert scorer.get_judge_weight("J02", "E01") == 1.0

    def test_calculate_page_score(self, mock_config):
        """Calculate weighted page score."""
        scorer = CrossJudgeScorer(mock_config)

        # Create judgments from two judges
        j1_judgment = PageJudgment(
            page_number=1,
            anon_id="test",
            judge_id="J01",
            dimension_scores=[
                DimensionScore("text_completeness", 8, 10, "Good"),
                DimensionScore("text_accuracy", 9, 10, "Great"),
            ],
        )

        j2_judgment = PageJudgment(
            page_number=1,
            anon_id="test",
            judge_id="J02",
            dimension_scores=[
                DimensionScore("text_completeness", 7, 10, "OK"),
                DimensionScore("text_accuracy", 8, 10, "Good"),
            ],
        )

        page_score = scorer.calculate_page_score(
            {"J01": j1_judgment, "J02": j2_judgment},
            "E01",
        )

        assert isinstance(page_score, PageScore)
        assert page_score.page_number == 1
        assert page_score.extractor_id == "E01"
        # Both judges have weight 1.0 for E01
        assert page_score.judge_weights == {"J01": 1.0, "J02": 1.0}

    def test_calculate_page_score_with_exclusion(self, mock_config):
        """Calculate page score when one judge is excluded."""
        scorer = CrossJudgeScorer(mock_config)

        j1_judgment = PageJudgment(
            page_number=1,
            anon_id="test",
            judge_id="J01",
            dimension_scores=[
                DimensionScore("text_completeness", 8, 10, "Good"),
            ],
        )

        j2_judgment = PageJudgment(
            page_number=1,
            anon_id="test",
            judge_id="J02",
            dimension_scores=[
                DimensionScore("text_completeness", 9, 10, "Great"),
            ],
        )

        # E07 is excluded from J01, only J02 should count
        page_score = scorer.calculate_page_score(
            {"J01": j1_judgment, "J02": j2_judgment},
            "E07",
        )

        # Only J02 should have weight
        assert page_score.judge_weights.get("J01", 0) == 0.0
        assert page_score.judge_weights["J02"] == 1.0

    def test_calculate_extractor_score(self, mock_config):
        """Calculate final extractor score."""
        scorer = CrossJudgeScorer(mock_config)

        # Create judgments
        page_judgment = PageJudgment(
            page_number=1,
            anon_id="test",
            judge_id="J01",
            dimension_scores=[
                DimensionScore("text_completeness", 8, 10, "Good"),
                DimensionScore("text_accuracy", 9, 10, "Great"),
                DimensionScore("table_extraction", 7, 10, "OK"),
                DimensionScore("layout_understanding", 8, 10, "Good"),
                DimensionScore("structure_bonus", 2, 3, "Nice"),
            ],
        )

        ext_judgment = ExtractorJudgment(
            extractor_id="E01",
            anon_id="test",
            judge_id="J01",
            document_name="test.pdf",
            page_judgments=[page_judgment],
        )

        score = scorer.calculate_extractor_score(
            extractor_id="E01",
            extractor_name="PyMuPDF",
            judgments={"J01": ext_judgment},
        )

        assert isinstance(score, ExtractorScore)
        assert score.extractor_id == "E01"
        assert score.extractor_name == "PyMuPDF"
        assert 0 <= score.final_score <= 1.0
        assert 0 <= score.normalized_score <= 100

    def test_calculate_all_scores_and_rank(self, mock_config):
        """Calculate scores for all extractors and rank them."""
        scorer = CrossJudgeScorer(mock_config)

        # Create judgments for two extractors
        def make_judgment(ext_id, score_value):
            page_judgment = PageJudgment(
                page_number=1,
                anon_id=f"anon_{ext_id}",
                judge_id="J01",
                dimension_scores=[
                    DimensionScore("text_completeness", score_value, 10, ""),
                    DimensionScore("text_accuracy", score_value, 10, ""),
                ],
            )
            return {
                "J01": ExtractorJudgment(
                    extractor_id=ext_id,
                    anon_id=f"anon_{ext_id}",
                    judge_id="J01",
                    document_name="test.pdf",
                    page_judgments=[page_judgment],
                )
            }

        all_judgments = {
            "E01": make_judgment("E01", 8),
            "E02": make_judgment("E02", 9),  # Higher score
        }

        scores = scorer.calculate_all_scores(
            all_judgments,
            {"E01": "PyMuPDF", "E02": "Tesseract"},
        )

        assert len(scores) == 2
        # E02 should be ranked first (higher score)
        assert scores[0].extractor_id == "E02"
        assert scores[0].rank == 1
        assert scores[1].extractor_id == "E01"
        assert scores[1].rank == 2


class TestJudgeAgreement:
    """Tests for judge agreement calculation."""

    @pytest.fixture
    def mock_config(self):
        """Create minimal mock config."""
        config = Mock()
        config.benchmark.name = "Test"
        config.benchmark.version = "1.0"
        config.document.source_pdf = "test.pdf"
        config.evaluation.dimensions = {}
        config.judges = {}
        config.extractors = {}
        return config

    def test_agreement_with_identical_scores(self, mock_config):
        """Perfect agreement when judges give identical scores."""
        scorer = CrossJudgeScorer(mock_config)

        scores = [
            ExtractorScore(
                extractor_id="E01",
                extractor_name="Test",
                rank=1,
                final_score=0.8,
                normalized_score=80,
                judge_raw_scores={"J01": 8.0, "J02": 8.0},
            ),
            ExtractorScore(
                extractor_id="E02",
                extractor_name="Test2",
                rank=2,
                final_score=0.6,
                normalized_score=60,
                judge_raw_scores={"J01": 6.0, "J02": 6.0},
            ),
        ]

        agreement = scorer._calculate_judge_agreement(scores)
        assert abs(agreement - 1.0) < 1e-10  # Perfect correlation (with floating point tolerance)

    def test_agreement_with_no_overlap(self, mock_config):
        """Agreement when judges don't overlap."""
        scorer = CrossJudgeScorer(mock_config)

        scores = [
            ExtractorScore(
                extractor_id="E07",
                extractor_name="GPT",
                rank=1,
                final_score=0.8,
                normalized_score=80,
                judge_raw_scores={"J02": 8.0},  # Only J02
            ),
        ]

        agreement = scorer._calculate_judge_agreement(scores)
        # Not enough data for correlation
        assert agreement == 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
