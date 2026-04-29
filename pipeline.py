"""
Orchestrates the full pipeline:
    generate -> validate -> correct (iterative) -> evaluate

Can be run on a single description or a batch.
"""
import time

from config import GENERATED_DIR, CORRECTED_DIR, VALIDATED_DIR
from generator import generate_test_code, generate_batch, TEST_DESCRIPTIONS
from validator import validate
from evaluator import Evaluator
from utils import setup_logger, save_json, timestamp_id

logger = setup_logger(__name__)


class Pipeline:
    """End-to-end pipeline for test code generation and correction."""

    def __init__(self):
        self.evaluator = Evaluator()
        self._corrector = None

    def _get_corrector(self):
        """Lazy-load the iterative corrector."""
        if self._corrector is None:
            from correctors.iterative import IterativeCorrector
            self._corrector = IterativeCorrector()
        return self._corrector

    def run_single(self, description: str, framework: str = "selenium") -> dict:
        """
        Run the full pipeline for a single test description.

        Returns dict with generated_code, original_validation, corrected_code,
        final_validation, iterative_result, metrics.
        """
        sample_id = timestamp_id()
        logger.info("Pipeline run [%s]: %s", sample_id, description[:60])

        # Step 1: Generate
        generated = generate_test_code(description, framework)
        code = generated["code"]

        # Step 2: Validate original
        original_validation = validate(code)
        logger.info(
            "Original validation: %d errors %s",
            len(original_validation.errors),
            original_validation.error_counts,
        )

        # Step 2b: Save validation result
        validation_data = {
            "sample_id": sample_id,
            "total_errors": len(original_validation.errors),
            "is_valid": original_validation.is_valid,
            "weighted_score": original_validation.weighted_score,
            "error_counts": original_validation.error_counts,
            "errors": [
                {
                    "category": e.category,
                    "message": e.message,
                    "line": e.line,
                    "severity": e.severity,
                    "suggestion": e.suggestion,
                }
                for e in original_validation.errors
            ],
        }
        save_json(validation_data, VALIDATED_DIR / f"validation_{sample_id}.json")

        # Step 3: Correct (iterative)
        corrected_code = code
        iterative_result = None
        start_time = time.time()

        corrector = self._get_corrector()
        iterative_result = corrector.correct(code)
        corrected_code = iterative_result.final_code

        correction_time = time.time() - start_time

        # Step 4: Validate corrected
        final_validation = validate(corrected_code)
        logger.info(
            "After correction: %d errors %s (%.1fs)",
            len(final_validation.errors),
            final_validation.error_counts,
            correction_time,
        )

        # Step 5: Record metrics
        metrics = self.evaluator.record_sample(
            sample_id=sample_id,
            description=description,
            original_validation=original_validation,
            iterative_result=iterative_result,
            correction_time=correction_time,
        )

        # Step 6: Save artifacts as JSON
        save_json({
            "sample_id": sample_id,
            "description": description,
            "framework": framework,
            "code": code,
            "code_lines": code.count("\n") + 1,
        }, GENERATED_DIR / f"test_{sample_id}.json")

        if corrected_code != code:
            save_json({
                "sample_id": sample_id,
                "original_code": code,
                "corrected_code": corrected_code,
                "iterations": iterative_result.total_iterations,
                "converged": iterative_result.converged,
                "strategies_used": iterative_result.strategies_used,
            }, CORRECTED_DIR / f"test_{sample_id}_corrected.json")

        return {
            "sample_id": sample_id,
            "description": description,
            "generated_code": code,
            "original_validation": original_validation,
            "corrected_code": corrected_code,
            "final_validation": final_validation,
            "iterative_result": iterative_result,
            "metrics": metrics,
        }

    def run_batch(
        self,
        descriptions: list[dict] | None = None,
        framework: str | None = None,
    ) -> list[dict]:
        """
        Run the pipeline on a list of description dicts.

        Uses TEST_DESCRIPTIONS by default.
        """
        if descriptions is None:
            descriptions = TEST_DESCRIPTIONS

        results = []
        total = len(descriptions)

        for i, desc in enumerate(descriptions, start=1):
            fw = framework or desc.get("framework", "selenium")
            logger.info("Processing %d/%d: %s", i, total, desc["description"][:60])

            try:
                result = self.run_single(desc["description"], fw)
                result["metadata"] = desc
                results.append(result)
            except Exception as e:
                logger.error("Failed on sample %d: %s", desc.get("id", i), e)
                results.append({"metadata": desc, "error": str(e)})

        # Export evaluation results
        paths = self.evaluator.export_results()
        summary = self.evaluator.generate_summary_text()
        logger.info("Batch complete. Results exported to: %s", paths)

        return results

    def run_comparison_experiment(self, descriptions: list[dict] | None = None) -> dict:
        """
        Run strategy comparison for the thesis.

        For each description, runs compare_strategies() from IterativeCorrector.
        """
        corrector = self._get_corrector()

        if descriptions is None:
            descriptions = TEST_DESCRIPTIONS

        comparisons = []
        total = len(descriptions)

        for i, desc in enumerate(descriptions, start=1):
            logger.info("Comparing %d/%d: %s", i, total, desc["description"][:60])
            try:
                generated = generate_test_code(desc["description"], desc.get("framework", "selenium"))
                comparison = corrector.compare_strategies(generated["code"])
                comparison["metadata"] = desc
                comparisons.append(comparison)
            except Exception as e:
                logger.error("Comparison failed for %d: %s", desc.get("id", i), e)

        # Save comparison results
        save_json({"samples": comparisons}, VALIDATED_DIR / "comparison_results.json")

        return {"samples": comparisons}
