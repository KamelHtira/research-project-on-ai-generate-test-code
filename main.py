"""
Entry point for the thesis pipeline.
Provides CLI interface for running experiments.

Usage:
    python main.py demo                          # Run a single demo
    python main.py demo "description"            # Run demo with custom description
    python main.py experiment --num-samples 100  # Run full batch experiment
    python main.py compare --num-samples 40      # Run strategy comparison
    python main.py validate                      # Validate a small sample
"""
import argparse

from pipeline import Pipeline
from generator import TEST_DESCRIPTIONS, get_descriptions_for_count
from utils import setup_logger

logger = setup_logger(__name__)


def run_single_demo(description: str | None = None):
    """Run a single example for demonstration/debugging."""
    if description is None:
        description = TEST_DESCRIPTIONS[0]["description"]

    pipeline = Pipeline()
    result = pipeline.run_single(description)

    print("\n" + "=" * 60)
    print("DEMO RESULT")
    print("=" * 60)
    print(f"Description: {description}")
    print(f"\n--- Generated Code ({len(result['generated_code'].splitlines())} lines) ---")
    print(result["generated_code"][:2000])
    print(f"\n--- Validation (Before Correction) ---")
    print(f"Total errors: {len(result['original_validation'].errors)}")
    print(f"Error counts: {result['original_validation'].error_counts}")
    print(f"Is valid (no blocking errors): {result['original_validation'].is_valid}")

    if result["original_validation"].errors:
        print(f"\nDetailed errors:")
        for e in result["original_validation"].errors:
            print(f"  [{e.category}] {e.message}")
            if e.suggestion:
                print(f"    -> {e.suggestion}")

    if result["iterative_result"] is not None:
        ir = result["iterative_result"]
        print(f"\n--- Correction ---")
        print(f"Iterations used: {ir.total_iterations}")
        print(f"Converged: {ir.converged}")
        print(f"Strategies used: {ir.strategies_used}")
        print(f"\n--- Validation (After Correction) ---")
        print(f"Total errors: {len(result['final_validation'].errors)}")
        print(f"Error counts: {result['final_validation'].error_counts}")

        if result["corrected_code"] != result["generated_code"]:
            print(f"\n--- Corrected Code ({len(result['corrected_code'].splitlines())} lines) ---")
            print(result["corrected_code"][:2000])


def run_full_experiment(num_samples: int = 40):
    """Run the complete thesis experiment: batch generation + correction + evaluation."""
    descriptions = get_descriptions_for_count(num_samples)
    print(f"Starting experiment with {len(descriptions)} samples...")

    pipeline = Pipeline()
    results = pipeline.run_batch(descriptions)

    summary = pipeline.evaluator.generate_summary_text()
    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60)
    print(summary)

    # Print per-category table
    table = pipeline.evaluator.per_category_table()
    if table:
        print(f"\nPer-category breakdown:")
        print(f"{'Category':>12s} | {'Before':>6s} | {'After':>5s} | {'Fix Rate':>8s}")
        print("-" * 40)
        for row in table:
            print(f"{row['category']:>12s} | {row['before']:>6d} | {row['after']:>5d} | {row['fix_rate']:>7.0%}")


def run_comparison(num_samples: int = 40):
    """Run the strategy comparison experiment for the thesis."""
    descriptions = get_descriptions_for_count(num_samples)
    print(f"Starting strategy comparison with {len(descriptions)} samples...")

    pipeline = Pipeline()
    results = pipeline.run_comparison_experiment(descriptions)

    if "error" in results:
        print(f"Comparison not available: {results['error']}")
        return

    # Print comparison summary
    print("\n" + "=" * 60)
    print("STRATEGY COMPARISON COMPLETE")
    print("=" * 60)

    if "samples" in results:
        rb_reductions = []
        mb_reductions = []
        combined_reductions = []
        for s in results["samples"]:
            rb_reductions.append(s.get("rule_based_only", {}).get("reduction_pct", 0))
            mb_reductions.append(s.get("model_based_only", {}).get("reduction_pct", 0))
            combined_reductions.append(s.get("combined_iterative", {}).get("reduction_pct", 0))

        n = len(results["samples"])
        print(f"Samples: {n}")
        print(f"Rule-based avg reduction:  {sum(rb_reductions)/n:.1f}%")
        print(f"Model-based avg reduction: {sum(mb_reductions)/n:.1f}%")
        print(f"Combined avg reduction:    {sum(combined_reductions)/n:.1f}%")


def run_validate_sample():
    """Generate and validate a small sample for quick testing."""
    from generator import generate_test_code
    from validator import validate

    descriptions = TEST_DESCRIPTIONS[:5]
    for desc in descriptions:
        print(f"\n{'=' * 60}")
        print(f"Test: {desc['description'][:60]}")
        print(f"{'=' * 60}")

        result = generate_test_code(desc["description"], desc.get("framework", "selenium"))
        validation = validate(result["code"])

        print(f"Errors: {len(validation.errors)} | Counts: {validation.error_counts}")
        for e in validation.errors:
            print(f"  [{e.category}] {e.message}")


def main():
    parser = argparse.ArgumentParser(
        description="AI Test Code Generation Pipeline - Master's Thesis"
    )
    subparsers = parser.add_subparsers(dest="command")

    # demo
    demo_parser = subparsers.add_parser("demo", help="Run a single demo")
    demo_parser.add_argument("description", nargs="?", default=None,
                             help="Custom test description")

    # experiment
    exp_parser = subparsers.add_parser("experiment", help="Run full batch experiment")
    exp_parser.add_argument("--num-samples", type=int, default=40,
                            help="Number of samples to generate (default: 40)")

    # compare
    cmp_parser = subparsers.add_parser("compare", help="Run strategy comparison")
    cmp_parser.add_argument("--num-samples", type=int, default=40,
                            help="Number of samples (default: 40)")

    # validate
    subparsers.add_parser("validate", help="Validate a small sample")

    args = parser.parse_args()

    if args.command == "demo":
        run_single_demo(args.description)
    elif args.command == "experiment":
        run_full_experiment(args.num_samples)
    elif args.command == "compare":
        run_comparison(args.num_samples)
    elif args.command == "validate":
        run_validate_sample()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
