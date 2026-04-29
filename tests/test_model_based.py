"""
Unit tests for correctors/model_based.py.

Includes prompt structure tests and mock-based tests (no LLM required).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from unittest.mock import patch, MagicMock
from correctors.model_based import ModelBasedCorrector, CorrectionResult, CorrectionAttempt
from validator import validate, ValidationResult, ErrorRecord


@pytest.fixture
def corrector():
    return ModelBasedCorrector()


# --- Prompt Building ---

class TestBuildCorrectionPrompt:
    def test_prompt_contains_code(self, corrector):
        code = "def test_example():\n    pass\n"
        validation = validate(code)
        prompt = corrector.build_correction_prompt(code, validation)
        assert "def test_example():" in prompt

    def test_prompt_contains_error_labels(self, corrector):
        code = "def login_test():\n    driver = webdriver.Chrome()\n"
        validation = validate(code)
        prompt = corrector.build_correction_prompt(code, validation)
        # Should contain category labels in uppercase
        assert "[IMPORT]" in prompt or "[CONVENTION]" in prompt or "[SEMANTIC]" in prompt

    def test_prompt_contains_fix_instructions(self, corrector):
        code = "def login_test():\n    driver = webdriver.Chrome()\n"
        validation = validate(code)
        prompt = corrector.build_correction_prompt(code, validation)
        assert "Fix Instructions" in prompt

    def test_prompt_contains_suggestions(self, corrector):
        code = "def login_test():\n    driver = webdriver.Chrome()\n"
        validation = validate(code)
        # Check that suggestions from the validator appear
        prompt = corrector.build_correction_prompt(code, validation)
        if any(e.suggestion for e in validation.errors):
            assert "Suggestion:" in prompt

    def test_prompt_ends_with_output_instruction(self, corrector):
        code = "def test_example():\n    pass\n"
        validation = validate(code)
        prompt = corrector.build_correction_prompt(code, validation)
        assert "Output ONLY the corrected Python code" in prompt

    def test_prompt_for_no_errors_returns_string(self, corrector):
        code = (
            "from selenium import webdriver\n\n\n"
            "def test_ok():\n"
            '    """Test ok."""\n'
            "    driver = webdriver.Chrome()\n"
            "    try:\n"
            "        driver.get('http://example.com')\n"
            "        assert driver.title\n"
            "    finally:\n"
            "        driver.quit()\n"
        )
        validation = validate(code)
        prompt = corrector.build_correction_prompt(code, validation)
        assert isinstance(prompt, str)


# --- Correction with Mock ---

class TestModelBasedWithMock:
    def test_correct_with_mock_ollama(self, corrector):
        """Mock ollama.chat to test correction without LLM."""
        code = "def login_test():\n    driver = webdriver.Chrome()\n"
        validation = validate(code)

        # Mock response: a corrected version
        mock_response = {
            "message": {
                "content": (
                    "```python\n"
                    "from selenium import webdriver\n\n\n"
                    "def test_login():\n"
                    '    """Test login."""\n'
                    "    driver = webdriver.Chrome()\n"
                    "    try:\n"
                    "        driver.get('http://example.com')\n"
                    "        assert driver.title\n"
                    "    finally:\n"
                    "        driver.quit()\n"
                    "```"
                )
            }
        }

        with patch("correctors.model_based.ollama.chat", return_value=mock_response):
            result = corrector.correct(code, validation)

        assert isinstance(result, CorrectionResult)
        assert result.strategy == "model_based"
        assert "from selenium import webdriver" in result.corrected_code
        assert result.errors_after <= result.errors_before

    def test_correct_tracks_attempt(self, corrector):
        """Verify that correction attempts are tracked."""
        code = "def test_broken():\n    pass\n"
        validation = validate(code)

        mock_response = {
            "message": {
                "content": "```python\ndef test_broken():\n    assert True\n```"
            }
        }

        with patch("correctors.model_based.ollama.chat", return_value=mock_response):
            corrector.correct(code, validation)

        assert len(corrector.attempts) == 1
        assert isinstance(corrector.attempts[0], CorrectionAttempt)

    def test_correct_handles_ollama_failure(self, corrector):
        """When Ollama fails, should return original code."""
        code = "def test_broken():\n    driver = webdriver.Chrome()\n"
        validation = validate(code)

        with patch("correctors.model_based.ollama.chat", side_effect=Exception("Connection refused")):
            result = corrector.correct(code, validation)

        assert result.corrected_code == code  # Falls back to original
        assert len(corrector.attempts) == 1

    def test_correct_handles_empty_response(self, corrector):
        """When model returns empty/short code, should keep original."""
        code = "def test_broken():\n    driver = webdriver.Chrome()\n"
        validation = validate(code)

        mock_response = {"message": {"content": "I can't fix this."}}

        with patch("correctors.model_based.ollama.chat", return_value=mock_response):
            result = corrector.correct(code, validation)

        # Should fall back to original since extraction yields nothing useful
        assert result.corrected_code == code

    def test_correct_no_errors_returns_unchanged(self, corrector):
        """Code with no errors should be returned as-is without calling Ollama."""
        code = (
            "from selenium import webdriver\n\n\n"
            "def test_ok():\n"
            '    """Test ok."""\n'
            "    driver = webdriver.Chrome()\n"
            "    try:\n"
            "        driver.get('http://example.com')\n"
            "        assert driver.title\n"
            "    finally:\n"
            "        driver.quit()\n"
        )
        validation = validate(code)

        # If there are no errors, ollama should NOT be called
        with patch("correctors.model_based.ollama.chat") as mock_chat:
            result = corrector.correct(code, validation)

            if not validation.errors:
                mock_chat.assert_not_called()
                assert result.corrected_code == code

    def test_success_rate_after_corrections(self, corrector):
        """Test success rate calculation after multiple attempts."""
        # Add some mock attempts
        corrector.attempts = [
            CorrectionAttempt("a", "b", "p", 5, 2, success=True),
            CorrectionAttempt("c", "d", "p", 5, 5, success=False),
            CorrectionAttempt("e", "f", "p", 3, 1, success=True),
        ]
        assert corrector.get_success_rate() == pytest.approx(2 / 3)

    def test_statistics(self, corrector):
        corrector.attempts = [
            CorrectionAttempt("a", "b", "p", 5, 2, success=True),
            CorrectionAttempt("c", "d", "p", 5, 5, success=False),
        ]
        stats = corrector.get_statistics()
        assert stats["total_attempts"] == 2
        assert stats["successful_corrections"] == 1
        assert stats["success_rate"] == 0.5


# --- Dataclass Tests ---

class TestDataclasses:
    def test_correction_result_defaults(self):
        result = CorrectionResult(
            original_code="original",
            corrected_code="corrected",
        )
        assert result.strategy == "model_based"
        assert result.errors_before == 0
        assert result.errors_after == 0
        assert result.applied_fixes == []

    def test_correction_attempt_defaults(self):
        attempt = CorrectionAttempt(
            original_code="orig",
            corrected_code="fixed",
            prompt="fix this",
            errors_before=5,
            errors_after=2,
            success=True,
        )
        assert attempt.success is True
        assert attempt.categories_before == {}
