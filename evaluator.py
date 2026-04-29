"""
Computes thesis-relevant metrics and exports results for analysis.

Metrics:
  - Error rate by category (before and after correction)
  - Correction success rate (per strategy)
  - Iterations needed for convergence
  - Weighted error score improvement
  - Per-category fix rate
"""
import csv
from dataclasses import dataclass, field, asdict
from pathlib import Path

from config import RESULTS_DIR, EXPORT_FORMAT, ERROR_CATEGORIES
from validator import ValidationResult
from correctors.iterative import IterativeResult
from utils import setup_logger, ensure_dir, save_json

logger = setup_logger(__name__)


@dataclass
class SampleMetrics:
    """Metrics for a single generated test code sample."""
    sample_id: str
    description: str
    original_error_count: int
    final_error_count: int
    errors_by_category_before: dict[str, int]
    errors_by_category_after: dict[str, int]
    weighted_score_before: float
    weighted_score_after: float
    iterations_used: int
    converged: bool
    strategies_used: dict[str, int]
    correction_time_seconds: float
    iteration_error_counts: list[int] = field(default_factory=list)


@dataclass
class AggregateMetrics:
    """Aggregated metrics across all samples in an experiment run."""
    total_samples: int
    avg_original_errors: float
    avg_final_errors: float
    overall_error_reduction_pct: float
    convergence_rate: float
    avg_iterations: float
    error_rate_by_category: dict[str, dict]
    strategy_effectiveness: dict[str, dict]
    avg_weighted_score_before: float
    avg_weighted_score_after: float


class Evaluator:
    """Collects per-sample metrics and computes aggregate statistics."""

    def __init__(self):
        self.samples: list[SampleMetrics] = []

    def record_sample(
        self,
        sample_id: str,
        description: str,
        original_validation: ValidationResult,
        iterative_result: IterativeResult | None,
        correction_time: float,
    ) -> SampleMetrics:
        """
        Record metrics for one pipeline run.

        If iterative_result is None (Phase 2 not implemented),
        records only the original validation metrics.
        """
        errors_before = original_validation.error_counts
        weighted_before = original_validation.weighted_score

        if iterative_result is not None:
            from validator import validate as _validate
            final_val = _validate(iterative_result.final_code)
            errors_after = final_val.error_counts
            weighted_after = final_val.weighted_score
            iterations = iterative_result.total_iterations
            converged = iterative_result.converged
            strategies = iterative_result.strategies_used

            # Build convergence trajectory
            error_trajectory = [iterative_result.original_errors]
            for rec in iterative_result.iterations:
                error_trajectory.append(rec.errors_at_end)
        else:
            errors_after = errors_before.copy()
            weighted_after = weighted_before
            iterations = 0
            converged = False
            strategies = {}
            error_trajectory = []

        metrics = SampleMetrics(
            sample_id=sample_id,
            description=description,
            original_error_count=sum(errors_before.values()),
            final_error_count=sum(errors_after.values()),
            errors_by_category_before=errors_before,
            errors_by_category_after=errors_after,
            weighted_score_before=weighted_before,
            weighted_score_after=weighted_after,
            iterations_used=iterations,
            converged=converged,
            strategies_used=strategies,
            correction_time_seconds=correction_time,
            iteration_error_counts=error_trajectory,
        )

        self.samples.append(metrics)
        return metrics

    def compute_aggregate(self) -> AggregateMetrics:
        """Compute averages and rates across all recorded samples."""
        if not self.samples:
            return AggregateMetrics(
                total_samples=0,
                avg_original_errors=0.0,
                avg_final_errors=0.0,
                overall_error_reduction_pct=0.0,
                convergence_rate=0.0,
                avg_iterations=0.0,
                error_rate_by_category={},
                strategy_effectiveness={},
                avg_weighted_score_before=0.0,
                avg_weighted_score_after=0.0,
            )

        n = len(self.samples)
        total_original = sum(s.original_error_count for s in self.samples)
        total_final = sum(s.final_error_count for s in self.samples)

        # Per-category aggregation
        category_stats = {}
        for cat in ERROR_CATEGORIES:
            before = sum(s.errors_by_category_before.get(cat, 0) for s in self.samples)
            after = sum(s.errors_by_category_after.get(cat, 0) for s in self.samples)
            reduction = (1 - after / before) * 100 if before > 0 else 0.0
            category_stats[cat] = {
                "total_before": before,
                "total_after": after,
                "reduction_pct": round(reduction, 1),
            }

        # Strategy effectiveness
        all_strategies: dict[str, dict] = {}
        for s in self.samples:
            for strategy, count in s.strategies_used.items():
                if strategy not in all_strategies:
                    all_strategies[strategy] = {"total_uses": 0}
                all_strategies[strategy]["total_uses"] += count

        return AggregateMetrics(
            total_samples=n,
            avg_original_errors=round(total_original / n, 2),
            avg_final_errors=round(total_final / n, 2),
            overall_error_reduction_pct=round(
                (1 - total_final / total_original) * 100 if total_original > 0 else 0.0, 1
            ),
            convergence_rate=round(
                sum(1 for s in self.samples if s.converged) / n * 100, 1
            ),
            avg_iterations=round(
                sum(s.iterations_used for s in self.samples) / n, 2
            ),
            error_rate_by_category=category_stats,
            strategy_effectiveness=all_strategies,
            avg_weighted_score_before=round(
                sum(s.weighted_score_before for s in self.samples) / n, 2
            ),
            avg_weighted_score_after=round(
                sum(s.weighted_score_after for s in self.samples) / n, 2
            ),
        )

    def export_results(self, filename_prefix: str = "results") -> dict[str, Path]:
        """Export sample-level and aggregate metrics to CSV and/or JSON."""
        ensure_dir(RESULTS_DIR)
        paths: dict[str, Path] = {}

        aggregate = self.compute_aggregate()

        if EXPORT_FORMAT in ("json", "both"):
            json_path = RESULTS_DIR / f"{filename_prefix}.json"
            data = {
                "samples": [asdict(s) for s in self.samples],
                "aggregate": asdict(aggregate),
            }
            save_json(data, json_path)
            paths["json"] = json_path
            logger.info("Exported JSON results to %s", json_path)

        if EXPORT_FORMAT in ("csv", "both"):
            csv_path = RESULTS_DIR / f"{filename_prefix}.csv"
            if self.samples:
                fieldnames = list(asdict(self.samples[0]).keys())
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    for s in self.samples:
                        row = asdict(s)
                        # Convert dicts to strings for CSV
                        for k, v in row.items():
                            if isinstance(v, dict):
                                row[k] = str(v)
                        writer.writerow(row)
            paths["csv"] = csv_path
            logger.info("Exported CSV results to %s", csv_path)

        return paths

    def generate_summary_text(self) -> str:
        """Produce a human-readable summary for the thesis results section."""
        agg = self.compute_aggregate()

        if agg.total_samples == 0:
            return "No samples recorded."

        lines = [
            f"Experiment Summary ({agg.total_samples} samples)",
            f"=" * 50,
            f"Average errors before correction: {agg.avg_original_errors}",
            f"Average errors after correction:  {agg.avg_final_errors}",
            f"Overall error reduction:          {agg.overall_error_reduction_pct}%",
            f"Convergence rate (0 errors):      {agg.convergence_rate}%",
            f"Average iterations used:          {agg.avg_iterations}",
            f"",
            f"Error reduction by category:",
        ]

        for cat, stats in agg.error_rate_by_category.items():
            lines.append(
                f"  {cat:12s}: {stats['total_before']:3d} -> {stats['total_after']:3d} "
                f"({stats['reduction_pct']}% reduction)"
            )

        return "\n".join(lines)

    def per_category_table(self) -> list[dict]:
        """Return data for a per-category comparison table."""
        agg = self.compute_aggregate()
        table = []
        for cat in ERROR_CATEGORIES:
            stats = agg.error_rate_by_category.get(cat, {})
            before = stats.get("total_before", 0)
            after = stats.get("total_after", 0)
            fix_rate = (1 - after / before) if before > 0 else 0.0
            table.append({
                "category": cat,
                "before": before,
                "after": after,
                "fix_rate": round(fix_rate, 2),
            })
        return table
