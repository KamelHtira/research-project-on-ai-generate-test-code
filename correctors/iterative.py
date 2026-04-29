"""
Iterative correction loop: generate -> validate -> correct -> validate -> ...
Combines rule-based and model-based strategies and tracks improvement per iteration.
"""
import time
from dataclasses import dataclass, field

from config import MAX_ITERATIONS, EARLY_STOP_ON_CLEAN
from validator import validate, ValidationResult
from utils import setup_logger

logger = setup_logger(__name__)


@dataclass
class IterationRecord:
    """Snapshot of one iteration in the correction loop."""
    iteration: int
    code: str
    validation: ValidationResult
    strategy_used: str
    errors_at_start: int
    errors_at_end: int
    fixes_applied: list[str] = field(default_factory=list)


@dataclass
class IterativeResult:
    """Full result of the iterative correction process."""
    original_code: str
    final_code: str
    iterations: list[IterationRecord] = field(default_factory=list)
    total_iterations: int = 0
    converged: bool = False
    original_errors: int = 0
    final_errors: int = 0

    @property
    def improvement_per_iteration(self) -> list[int]:
        """Errors reduced per iteration (for plotting convergence)."""
        return [
            rec.errors_at_start - rec.errors_at_end
            for rec in self.iterations
        ]

    @property
    def strategies_used(self) -> dict[str, int]:
        """Count how many times each strategy was used."""
        counts: dict[str, int] = {}
        for rec in self.iterations:
            counts[rec.strategy_used] = counts.get(rec.strategy_used, 0) + 1
        return counts


class IterativeCorrector:
    """
    Orchestrates the correction feedback loop.

    Strategy selection:
        - Iteration 1: rule-based (fast, free)
        - Iteration 2+: model-based if rule-based didn't improve
        - Stop on 0 errors or no improvement from either strategy
    """

    def __init__(self):
        from correctors.rule_based import RuleBasedCorrector
        from correctors.model_based import ModelBasedCorrector
        self.rule_corrector = RuleBasedCorrector()
        self.model_corrector = ModelBasedCorrector()

    def correct(self, code: str) -> IterativeResult:
        """
        Run the full iterative correction loop.

        Returns IterativeResult with full iteration history.
        """
        # Initial validation
        current_validation = validate(code)
        original_errors = len(current_validation.errors)
        current_code = code

        logger.info("Starting iterative correction: %d initial errors", original_errors)

        # If already clean, return immediately
        if original_errors == 0 and EARLY_STOP_ON_CLEAN:
            logger.info("Code is already clean, no corrections needed")
            return IterativeResult(
                original_code=code,
                final_code=code,
                total_iterations=0,
                converged=True,
                original_errors=0,
                final_errors=0,
            )

        iterations: list[IterationRecord] = []
        last_strategy = None
        no_improvement_count = 0

        for i in range(1, MAX_ITERATIONS + 1):
            errors_at_start = len(current_validation.errors)

            # Strategy selection:
            # - Iteration 1: always rule-based (fast, free)
            # - Subsequent: alternate based on improvement
            if i == 1:
                strategy = "rule_based"
            elif last_strategy == "rule_based":
                strategy = "model_based"
            else:
                strategy = "rule_based"

            logger.info(
                "Iteration %d/%d: strategy=%s, errors=%d",
                i, MAX_ITERATIONS, strategy, errors_at_start,
            )

            # Apply correction
            if strategy == "rule_based":
                result = self.rule_corrector.correct(
                    current_code, current_validation
                )
                corrected_code = result.corrected_code
                fixes = result.applied_fixes
            else:
                result = self.model_corrector.correct(
                    current_code, current_validation
                )
                corrected_code = result.corrected_code
                fixes = result.applied_fixes

            # Re-validate
            new_validation = validate(corrected_code)
            errors_at_end = len(new_validation.errors)

            # Record iteration
            record = IterationRecord(
                iteration=i,
                code=corrected_code,
                validation=new_validation,
                strategy_used=strategy,
                errors_at_start=errors_at_start,
                errors_at_end=errors_at_end,
                fixes_applied=fixes,
            )
            iterations.append(record)
            last_strategy = strategy

            logger.info(
                "Iteration %d result: %d -> %d errors",
                i, errors_at_start, errors_at_end,
            )

            # Update current state
            current_code = corrected_code
            current_validation = new_validation

            # Early stop: converged (0 errors)
            if errors_at_end == 0 and EARLY_STOP_ON_CLEAN:
                logger.info("Converged at iteration %d (0 errors)", i)
                return IterativeResult(
                    original_code=code,
                    final_code=current_code,
                    iterations=iterations,
                    total_iterations=i,
                    converged=True,
                    original_errors=original_errors,
                    final_errors=0,
                )

            # Early stop: no improvement
            if errors_at_end >= errors_at_start:
                no_improvement_count += 1
            else:
                no_improvement_count = 0

            # Stop if both strategies failed to improve (2 consecutive no-improvement)
            if no_improvement_count >= 2:
                logger.info(
                    "Stopping: no improvement from 2 consecutive iterations"
                )
                break

        final_errors = len(current_validation.errors)
        return IterativeResult(
            original_code=code,
            final_code=current_code,
            iterations=iterations,
            total_iterations=len(iterations),
            converged=(final_errors == 0),
            original_errors=original_errors,
            final_errors=final_errors,
        )

    def compare_strategies(self, code: str) -> dict:
        """
        Run both strategies independently on the same code (for thesis comparison).

        Returns dict with rule_based_only, model_based_only, combined_iterative results.
        """
        original_validation = validate(code)
        original_errors = len(original_validation.errors)

        logger.info("Comparing strategies on code with %d errors", original_errors)

        # --- Rule-based only (single pass) ---
        t0 = time.time()
        rb_result = self.rule_corrector.correct(code, original_validation)
        rb_time = time.time() - t0

        rb_final = validate(rb_result.corrected_code)
        rb_errors_after = len(rb_final.errors)
        rb_reduction = (
            (1 - rb_errors_after / original_errors) * 100
            if original_errors > 0 else 0.0
        )

        # --- Model-based only (single pass) ---
        t0 = time.time()
        mb_result = self.model_corrector.correct(code, original_validation)
        mb_time = time.time() - t0

        mb_final = validate(mb_result.corrected_code)
        mb_errors_after = len(mb_final.errors)
        mb_reduction = (
            (1 - mb_errors_after / original_errors) * 100
            if original_errors > 0 else 0.0
        )

        # --- Combined iterative (full loop) ---
        t0 = time.time()
        iterative_result = self.correct(code)
        combined_time = time.time() - t0

        combined_reduction = (
            (1 - iterative_result.final_errors / original_errors) * 100
            if original_errors > 0 else 0.0
        )

        return {
            "original_errors": original_errors,
            "rule_based_only": {
                "errors_after": rb_errors_after,
                "time_seconds": round(rb_time, 3),
                "reduction_pct": round(rb_reduction, 1),
                "fixes_applied": rb_result.applied_fixes,
            },
            "model_based_only": {
                "errors_after": mb_errors_after,
                "time_seconds": round(mb_time, 3),
                "reduction_pct": round(mb_reduction, 1),
                "fixes_applied": mb_result.applied_fixes,
            },
            "combined_iterative": {
                "errors_after": iterative_result.final_errors,
                "time_seconds": round(combined_time, 3),
                "reduction_pct": round(combined_reduction, 1),
                "iterations": iterative_result.total_iterations,
                "converged": iterative_result.converged,
                "strategies_used": iterative_result.strategies_used,
            },
        }
