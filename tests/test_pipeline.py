"""
Integration tests for the full pipeline.

Tests marked @pytest.mark.slow require Ollama running with mistral:7b.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from pipeline import Pipeline
from evaluator import Evaluator


class TestEvaluator:
    def test_empty_evaluator(self):
        evaluator = Evaluator()
        agg = evaluator.compute_aggregate()
        assert agg.total_samples == 0

    def test_summary_text_empty(self):
        evaluator = Evaluator()
        text = evaluator.generate_summary_text()
        assert "No samples" in text

    def test_per_category_table_empty(self):
        evaluator = Evaluator()
        table = evaluator.per_category_table()
        assert len(table) == 5  # 5 error categories


@pytest.mark.slow
class TestPipelineIntegration:
    """These tests require Ollama running locally."""

    def test_single_run_produces_result(self):
        pipeline = Pipeline()
        result = pipeline.run_single("Test that a page title contains expected text")
        assert "generated_code" in result
        assert result["generated_code"]  # non-empty
        assert "original_validation" in result
        assert result["original_validation"].error_counts is not None

    def test_validation_runs_on_generated_code(self):
        pipeline = Pipeline()
        result = pipeline.run_single("Test login with valid credentials")
        validation = result["original_validation"]
        # Should detect at least some issues in LLM-generated code
        assert isinstance(validation.error_counts, dict)
        assert "syntax" in validation.error_counts
