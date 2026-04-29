"""
Correction strategies for fixing errors in generated test code.

Three strategies:
  - rule_based: Pattern-matching, fast, deterministic
  - model_based: Send errors back to LLaMA for correction
  - iterative: Loop of validate-correct until clean or max iterations
"""
from correctors.rule_based import RuleBasedCorrector
from correctors.model_based import ModelBasedCorrector
from correctors.iterative import IterativeCorrector

__all__ = ["RuleBasedCorrector", "ModelBasedCorrector", "IterativeCorrector"]
