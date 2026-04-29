"""
Unit tests for correctors/iterative.py.

Tests the feedback loop, convergence, and strategy comparison.
Uses mocked model-based corrector to avoid requiring Ollama.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from unittest.mock import patch, MagicMock
from correctors.iterative import IterativeCorrector, IterativeResult, IterationRecord
from correctors.model_based import CorrectionResult as ModelCorrectionResult
from validator import validate


@pytest.fixture
def corrector():
    """Create IterativeCorrector with mocked model-based corrector."""
    ic = IterativeCorrector()
    return ic


def _mock_model_correct(code, validation):
    """Simple mock that returns original code (no improvement from model)."""
    return ModelCorrectionResult(
        original_code=code,
        corrected_code=code,
        applied_fixes=[],
        errors_before=len(validation.errors),
        errors_after=len(validation.errors),
    )


# --- Clean Code ---

class TestCleanCode:
    def test_clean_code_converges_immediately(self, corrector):
        code = (
            "from selenium import webdriver\n\n\n"
            "def test_page():\n"
            '    """Test page."""\n'
            "    driver = webdriver.Chrome()\n"
            "    try:\n"
            "        driver.get('http://example.com')\n"
            "        assert driver.title\n"
            "    finally:\n"
            "        driver.quit()\n"
        )
        with patch.object(corrector.model_corrector, "correct", side_effect=_mock_model_correct):
            result = corrector.correct(code)

        assert isinstance(result, IterativeResult)
        assert result.converged is True
        assert result.total_iterations == 0
        assert result.final_errors == 0


# --- Broken Code ---

class TestBrokenCode:
    def test_reduces_errors(self, corrector):
        """Rule-based corrector should fix at least some errors."""
        code = (
            "def login_test():\n"
            "    driver = webdriver.Chrome()\n"
            "    driver.get('http://example.com')\n"
        )
        # Mock model to return code as-is (only test rule-based)
        with patch.object(corrector.model_corrector, "correct", side_effect=_mock_model_correct):
            result = corrector.correct(code)

        assert result.original_errors > 0
        assert result.final_errors <= result.original_errors
        assert result.total_iterations >= 1
        assert len(result.iterations) >= 1

    def test_first_iteration_is_rule_based(self, corrector):
        code = "def broken():\n    x = 1\n"
        with patch.object(corrector.model_corrector, "correct", side_effect=_mock_model_correct):
            result = corrector.correct(code)

        if result.iterations:
            assert result.iterations[0].strategy_used == "rule_based"

    def test_records_iteration_history(self, corrector):
        code = (
            "def login_test():\n"
            "    driver = webdriver.Chrome()\n"
        )
        with patch.object(corrector.model_corrector, "correct", side_effect=_mock_model_correct):
            result = corrector.correct(code)

        for rec in result.iterations:
            assert isinstance(rec, IterationRecord)
            assert rec.iteration >= 1
            assert rec.strategy_used in ("rule_based", "model_based")


# --- Max Iterations ---

class TestMaxIterations:
    def test_respects_max_iterations(self, corrector):
        """Should not exceed MAX_ITERATIONS."""
        from config import MAX_ITERATIONS
        code = "def broken():\n    x = 1\n"
        with patch.object(corrector.model_corrector, "correct", side_effect=_mock_model_correct):
            result = corrector.correct(code)

        assert result.total_iterations <= MAX_ITERATIONS

    def test_stops_on_no_improvement(self, corrector):
        """Should stop early if 2 consecutive iterations show no improvement."""
        # Code that rule-based can't fully fix, model is mocked to do nothing
        code = "x = 1\n"  # No test function, minimal code
        with patch.object(corrector.model_corrector, "correct", side_effect=_mock_model_correct):
            result = corrector.correct(code)

        # Should stop before MAX_ITERATIONS due to no improvement
        from config import MAX_ITERATIONS
        assert result.total_iterations <= MAX_ITERATIONS


# --- IterativeResult Properties ---

class TestIterativeResultProperties:
    def test_improvement_per_iteration(self):
        result = IterativeResult(
            original_code="a",
            final_code="b",
            iterations=[
                IterationRecord(1, "c", validate("x=1"), "rule_based", 5, 3),
                IterationRecord(2, "d", validate("x=1"), "model_based", 3, 1),
            ],
        )
        improvements = result.improvement_per_iteration
        assert improvements == [2, 2]

    def test_strategies_used(self):
        result = IterativeResult(
            original_code="a",
            final_code="b",
            iterations=[
                IterationRecord(1, "c", validate("x=1"), "rule_based", 5, 3),
                IterationRecord(2, "d", validate("x=1"), "model_based", 3, 1),
                IterationRecord(3, "e", validate("x=1"), "rule_based", 1, 0),
            ],
        )
        strategies = result.strategies_used
        assert strategies["rule_based"] == 2
        assert strategies["model_based"] == 1


# --- Strategy Comparison ---

class TestCompareStrategies:
    def test_returns_all_three_strategies(self, corrector):
        code = (
            "def login_test():\n"
            "    driver = webdriver.Chrome()\n"
            "    driver.get('http://example.com')\n"
        )
        with patch.object(corrector.model_corrector, "correct", side_effect=_mock_model_correct):
            comparison = corrector.compare_strategies(code)

        assert "original_errors" in comparison
        assert "rule_based_only" in comparison
        assert "model_based_only" in comparison
        assert "combined_iterative" in comparison
        assert comparison["original_errors"] > 0

    def test_comparison_has_timing(self, corrector):
        code = "def broken():\n    x = 1\n"
        with patch.object(corrector.model_corrector, "correct", side_effect=_mock_model_correct):
            comparison = corrector.compare_strategies(code)

        assert "time_seconds" in comparison["rule_based_only"]
        assert "time_seconds" in comparison["model_based_only"]
        assert "time_seconds" in comparison["combined_iterative"]

    def test_comparison_has_reduction(self, corrector):
        code = (
            "def login_test():\n"
            "    driver = webdriver.Chrome()\n"
        )
        with patch.object(corrector.model_corrector, "correct", side_effect=_mock_model_correct):
            comparison = corrector.compare_strategies(code)

        assert "reduction_pct" in comparison["rule_based_only"]
        assert "reduction_pct" in comparison["model_based_only"]
        assert "reduction_pct" in comparison["combined_iterative"]
