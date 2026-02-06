"""Tests for judges."""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.judges.base import BaseJudge
from src.judges.gpt_judge import GPTJudge
from src.judges.gemini_judge import GeminiJudge
from src.models.extraction import PageExtraction
from src.models.judgment import DimensionScore, PageJudgment


class TestBaseJudge:
    """Tests for BaseJudge."""

    def test_base_judge_is_abstract(self):
        """BaseJudge cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseJudge()

    def test_judge_can_judge_checks_exclusions(self):
        """can_judge respects excluded extractors."""
        judge = GPTJudge()

        assert not judge.can_judge("E07")  # GPT extractor excluded
        assert judge.can_judge("E01")  # PyMuPDF allowed
        assert judge.can_judge("E08")  # Gemini Flash allowed

    def test_judge_weight_calculation(self):
        """get_weight returns correct weights."""
        gpt_judge = GPTJudge()

        assert gpt_judge.get_weight("E07") == 0.0  # Excluded
        assert gpt_judge.get_weight("E01") == 1.0  # Normal

        gemini_judge = GeminiJudge()

        assert gemini_judge.get_weight("E09") == 0.0  # Excluded
        assert gemini_judge.get_weight("E08") == 0.5  # Reduced
        assert gemini_judge.get_weight("E01") == 1.0  # Normal


class TestGPTJudge:
    """Tests for GPT judge."""

    def test_judge_metadata(self):
        """Judge has correct metadata."""
        judge = GPTJudge()

        assert judge.JUDGE_ID == "J01"
        assert judge.JUDGE_NAME == "GPT-5.2 Judge"
        assert judge.PROVIDER == "openai"

    def test_cross_judge_rules(self):
        """GPT judge excludes GPT extractor."""
        judge = GPTJudge()

        assert "E07" in judge.EXCLUDED_EXTRACTORS

    def test_judge_page_returns_judgment(self):
        """judge_page returns PageJudgment."""
        # Setup mock response
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content='{"text_completeness": {"score": 8, "reasoning": "Good"}, "text_accuracy": {"score": 9, "reasoning": "Accurate"}, "table_extraction": {"score": 7, "reasoning": "OK"}, "layout_understanding": {"score": 8, "reasoning": "Good"}, "structure_bonus": {"score": 2, "reasoning": "Nice"}, "overall_reasoning": "Overall good"}'))]
        mock_response.usage = Mock(prompt_tokens=100, completion_tokens=50)

        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response

        judge = GPTJudge(config={"api_key": "test"})
        judge._client = mock_client  # Inject mock client directly

        page = PageExtraction(page_number=1, text="Test content")
        judgment = judge.judge_page(page, anon_id="anon_TEST")

        assert isinstance(judgment, PageJudgment)
        assert judgment.page_number == 1
        assert judgment.anon_id == "anon_TEST"
        assert judgment.judge_id == "J01"
        assert len(judgment.dimension_scores) > 0


class TestGeminiJudge:
    """Tests for Gemini judge."""

    def test_judge_metadata(self):
        """Judge has correct metadata."""
        judge = GeminiJudge()

        assert judge.JUDGE_ID == "J02"
        assert judge.JUDGE_NAME == "Gemini Pro Judge"
        assert judge.PROVIDER == "google"

    def test_cross_judge_rules(self):
        """Gemini judge excludes Gemini Pro, reduces Gemini Flash."""
        judge = GeminiJudge()

        assert "E09" in judge.EXCLUDED_EXTRACTORS
        assert "E08" in judge.REDUCED_WEIGHT_EXTRACTORS


class TestDimensionScore:
    """Tests for DimensionScore."""

    def test_dimension_score_creation(self):
        """DimensionScore stores all fields."""
        score = DimensionScore(
            dimension="text_completeness",
            score=8.5,
            max_score=10,
            reasoning="Good coverage",
        )

        assert score.dimension == "text_completeness"
        assert score.score == 8.5
        assert score.max_score == 10
        assert not score.is_na

    def test_dimension_score_na(self):
        """DimensionScore can be N/A."""
        score = DimensionScore(
            dimension="table_extraction",
            score=7,
            max_score=10,
            reasoning="No tables",
            is_na=True,
        )

        assert score.is_na


class TestPageJudgment:
    """Tests for PageJudgment."""

    def test_page_judgment_calculates_overall(self):
        """PageJudgment calculates overall score."""
        judgment = PageJudgment(
            page_number=1,
            anon_id="test",
            judge_id="J01",
            dimension_scores=[
                DimensionScore("text_completeness", 8, 10, "Good"),
                DimensionScore("text_accuracy", 9, 10, "Great"),
            ],
        )

        assert judgment.overall_score == 8.5  # (8 + 9) / 2

    def test_page_judgment_to_dict(self):
        """PageJudgment can be serialized."""
        judgment = PageJudgment(
            page_number=1,
            anon_id="test",
            judge_id="J01",
            dimension_scores=[
                DimensionScore("text_completeness", 8, 10, "Good"),
            ],
        )

        data = judgment.to_dict()
        assert data["page_number"] == 1
        assert data["anon_id"] == "test"
        assert len(data["dimension_scores"]) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
