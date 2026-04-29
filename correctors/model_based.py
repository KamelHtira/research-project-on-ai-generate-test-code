"""
Send broken code + error details back to LLaMA for AI-powered correction.

Uses structured prompts with error context and fix instructions.
"""
import ollama
from dataclasses import dataclass, field

from config import MODEL_NAME, CORRECTION_TEMPERATURE, CORRECTION_MAX_TOKENS
from validator import ValidationResult, ErrorRecord, validate
from utils import setup_logger, extract_code_from_markdown

logger = setup_logger(__name__)


@dataclass
class CorrectionAttempt:
    """Record of a single correction attempt for tracking."""
    original_code: str
    corrected_code: str
    prompt: str
    errors_before: int
    errors_after: int
    categories_before: dict[str, int] = field(default_factory=dict)
    categories_after: dict[str, int] = field(default_factory=dict)
    success: bool = False


@dataclass
class CorrectionResult:
    """Result from model-based correction."""
    original_code: str
    corrected_code: str
    applied_fixes: list[str] = field(default_factory=list)
    errors_before: int = 0
    errors_after: int = 0
    strategy: str = "model_based"


class ModelBasedCorrector:
    """
    Uses LLaMA via Ollama to correct errors in generated test code.
    Tracks correction attempts and success rates for evaluation.
    """

    def __init__(self):
        self.attempts: list[CorrectionAttempt] = []

    def build_correction_prompt(self, code: str, validation: ValidationResult) -> str:
        """
        Construct a structured prompt for error correction.

        Includes: original code, numbered error list, fix instructions.
        """
        # Build numbered error list
        error_lines = []
        for i, err in enumerate(validation.errors, start=1):
            line_info = f" (line {err.line})" if err.line else ""
            error_lines.append(
                f"  {i}. [{err.category.upper()}]{line_info}: {err.message}"
            )
            if err.suggestion:
                error_lines.append(f"     Suggestion: {err.suggestion}")

        error_block = "\n".join(error_lines)

        # Build category-specific fix instructions
        categories_present = {e.category for e in validation.errors}
        instructions = []

        if "import" in categories_present:
            instructions.append(
                "- Add any missing import statements at the top of the file. "
                "Common imports: `from selenium import webdriver`, "
                "`from selenium.webdriver.common.by import By`, "
                "`from selenium.webdriver.support.ui import WebDriverWait`, "
                "`from selenium.webdriver.support import expected_conditions as EC`."
            )

        if "convention" in categories_present:
            instructions.append(
                "- Ensure all test functions start with `test_` prefix. "
                "Ensure test classes start with `Test` prefix. "
                "Follow pytest naming conventions."
            )

        if "semantic" in categories_present:
            instructions.append(
                "- Add meaningful assertions (assert statements) to every test function. "
                "Wrap WebDriver usage in try/finally with driver.quit() in finally block. "
                "Replace time.sleep() with WebDriverWait for explicit waits. "
                "Replace bare `except:` with `except Exception:`."
            )

        if "style" in categories_present:
            instructions.append(
                "- Remove trailing whitespace. "
                "Add docstrings to test functions. "
                "Remove excessive blank lines."
            )

        if "syntax" in categories_present:
            instructions.append(
                "- Fix all syntax errors so the code is valid Python."
            )

        instructions_block = "\n".join(instructions)

        prompt = f"""You are an expert Python test automation engineer. Your task is to fix errors in the following test code.

## Original Code
```python
{code}
```

## Errors Found ({len(validation.errors)} total)
{error_block}

## Fix Instructions
{instructions_block}

## Rules
- Fix ALL listed errors
- Keep the same test logic and structure
- Do not add new test functions or remove existing ones
- Ensure all imports are present
- Ensure proper resource cleanup (driver.quit())
- Use explicit waits instead of time.sleep()
- Output ONLY the corrected Python code, no explanations"""

        return prompt

    def correct(self, code: str, validation: ValidationResult) -> CorrectionResult:
        """
        Send code + errors to LLaMA and parse the corrected output.
        Uses lower temperature (0.3) for precision.
        """
        if not validation.errors:
            return CorrectionResult(
                original_code=code,
                corrected_code=code,
                errors_before=0,
                errors_after=0,
            )

        prompt = self.build_correction_prompt(code, validation)
        errors_before = len(validation.errors)
        categories_before = validation.error_counts.copy()

        logger.info(
            "Sending correction request to %s (%d errors)",
            MODEL_NAME, errors_before,
        )

        try:
            response = ollama.chat(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                options={
                    "temperature": CORRECTION_TEMPERATURE,
                    "num_predict": CORRECTION_MAX_TOKENS,
                },
            )

            raw_response = response["message"]["content"]
            corrected_code = extract_code_from_markdown(raw_response)

            # Fallback: if extraction failed or code is too short, use original
            if not corrected_code or len(corrected_code.strip()) < 20:
                logger.warning("Model returned invalid/empty code, keeping original")
                corrected_code = code

        except Exception as e:
            logger.error("Ollama call failed: %s", e)
            corrected_code = code

        # Re-validate corrected code
        final_validation = validate(corrected_code)
        errors_after = len(final_validation.errors)
        categories_after = final_validation.error_counts.copy()

        # Determine which fixes were applied by comparing categories
        applied_fixes = []
        for cat, count_before in categories_before.items():
            count_after = categories_after.get(cat, 0)
            if count_after < count_before:
                fixed = count_before - count_after
                applied_fixes.append(
                    f"Fixed {fixed} {cat} error(s) via model"
                )

        # Check for regressions
        for cat, count_after in categories_after.items():
            count_before = categories_before.get(cat, 0)
            if count_after > count_before:
                new_errors = count_after - count_before
                applied_fixes.append(
                    f"Regression: {new_errors} new {cat} error(s)"
                )

        success = errors_after < errors_before

        # Track attempt
        attempt = CorrectionAttempt(
            original_code=code,
            corrected_code=corrected_code,
            prompt=prompt,
            errors_before=errors_before,
            errors_after=errors_after,
            categories_before=categories_before,
            categories_after=categories_after,
            success=success,
        )
        self.attempts.append(attempt)

        logger.info(
            "Model correction: %d -> %d errors (%s)",
            errors_before, errors_after,
            "improved" if success else "no improvement",
        )

        return CorrectionResult(
            original_code=code,
            corrected_code=corrected_code,
            applied_fixes=applied_fixes,
            errors_before=errors_before,
            errors_after=errors_after,
        )

    def get_success_rate(self) -> float:
        """Fraction of attempts where errors_after < errors_before."""
        if not self.attempts:
            return 0.0
        return sum(1 for a in self.attempts if a.success) / len(self.attempts)

    def get_statistics(self) -> dict:
        """Summary statistics of all correction attempts."""
        return {
            "total_attempts": len(self.attempts),
            "successful_corrections": sum(1 for a in self.attempts if a.success),
            "success_rate": self.get_success_rate(),
        }
