"""
Detects errors in generated test code across 5 categories:
syntax, import, convention, semantic, style.

Each checker returns a list of ErrorRecord instances.
"""
import ast
import re
from dataclasses import dataclass, field

from config import ERROR_CATEGORIES, SEVERITY_WEIGHTS
from utils import setup_logger

logger = setup_logger(__name__)


@dataclass
class ErrorRecord:
    """Single detected error."""
    category: str
    message: str
    line: int | None = None
    severity: float = 0.5
    suggestion: str = ""


@dataclass
class ValidationResult:
    """Aggregated result of validating one code snippet."""
    code: str
    errors: list[ErrorRecord] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """True if no errors with severity >= 0.8 (blocking)."""
        return not any(e.severity >= 0.8 for e in self.errors)

    @property
    def error_counts(self) -> dict[str, int]:
        """Count errors per category."""
        counts = {cat: 0 for cat in ERROR_CATEGORIES}
        for e in self.errors:
            counts[e.category] = counts.get(e.category, 0) + 1
        return counts

    @property
    def weighted_score(self) -> float:
        """Sum of severity weights. Lower is better, 0.0 is perfect."""
        return sum(e.severity for e in self.errors)

    def errors_by_category(self, category: str) -> list[ErrorRecord]:
        return [e for e in self.errors if e.category == category]


# ---------------------------------------------------------------------------
# Known import mappings: name used in code -> required import statement
# ---------------------------------------------------------------------------
KNOWN_IMPORTS = {
    "webdriver": "from selenium import webdriver",
    "By": "from selenium.webdriver.common.by import By",
    "WebDriverWait": "from selenium.webdriver.support.ui import WebDriverWait",
    "expected_conditions": "from selenium.webdriver.support import expected_conditions as EC",
    "EC": "from selenium.webdriver.support import expected_conditions as EC",
    "Keys": "from selenium.webdriver.common.keys import Keys",
    "Options": "from selenium.webdriver.chrome.options import Options",
    "ActionChains": "from selenium.webdriver.common.action_chains import ActionChains",
    "Select": "from selenium.webdriver.support.ui import Select",
    "pytest": "import pytest",
    "sync_playwright": "from playwright.sync_api import sync_playwright",
}


def _can_parse(code: str) -> bool:
    """Return True if code parses without syntax errors."""
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


# ---------------------------------------------------------------------------
# Checker: syntax
# ---------------------------------------------------------------------------
def check_syntax(code: str) -> list[ErrorRecord]:
    """Check Python syntax using ast.parse()."""
    try:
        ast.parse(code)
        return []
    except SyntaxError as e:
        return [ErrorRecord(
            category="syntax",
            message=str(e.msg),
            line=e.lineno,
            severity=SEVERITY_WEIGHTS["syntax"],
            suggestion=f"Fix syntax near: {e.text.strip() if e.text else '(unknown)'}",
        )]


# ---------------------------------------------------------------------------
# Checker: imports
# ---------------------------------------------------------------------------
def check_imports(code: str) -> list[ErrorRecord]:
    """Detect names used but never imported."""
    if not _can_parse(code):
        return []

    tree = ast.parse(code)
    errors = []

    # Collect all imported names
    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_names.add(node.module.split(".")[0])
            for alias in node.names:
                imported_names.add(alias.asname or alias.name)

    # Collect all Name references
    used_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used_names.add(node.id)
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                used_names.add(node.value.id)

    # Check known imports
    for name, import_stmt in KNOWN_IMPORTS.items():
        if name in used_names and name not in imported_names:
            errors.append(ErrorRecord(
                category="import",
                message=f"'{name}' is used but not imported",
                severity=SEVERITY_WEIGHTS["import"],
                suggestion=f"Add: {import_stmt}",
            ))

    return errors


# ---------------------------------------------------------------------------
# Checker: conventions
# ---------------------------------------------------------------------------
def check_conventions(code: str) -> list[ErrorRecord]:
    """Check pytest naming and structural conventions."""
    if not _can_parse(code):
        return []

    tree = ast.parse(code)
    errors = []

    functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    classes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]

    # Check test function naming
    has_test_func = any(f.name.startswith("test_") for f in functions)
    non_test_with_assert = [
        f for f in functions
        if not f.name.startswith("test_")
        and not f.name.startswith("_")
        and any(isinstance(n, ast.Assert) for n in ast.walk(f))
    ]

    if not has_test_func and functions:
        errors.append(ErrorRecord(
            category="convention",
            message="No test function found (must start with test_)",
            severity=SEVERITY_WEIGHTS["convention"],
            suggestion="Rename functions to start with test_",
        ))

    for f in non_test_with_assert:
        errors.append(ErrorRecord(
            category="convention",
            message=f"Function '{f.name}' contains assertions but doesn't start with test_",
            line=f.lineno,
            severity=SEVERITY_WEIGHTS["convention"],
            suggestion=f"Rename to test_{f.name}",
        ))

    # Check test class naming
    for cls in classes:
        has_test_methods = any(
            isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
            for n in ast.walk(cls)
        )
        if has_test_methods and not cls.name.startswith("Test"):
            errors.append(ErrorRecord(
                category="convention",
                message=f"Class '{cls.name}' contains test methods but doesn't start with Test",
                line=cls.lineno,
                severity=SEVERITY_WEIGHTS["convention"],
                suggestion=f"Rename to Test{cls.name}",
            ))

    # Check for print() statements
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "print":
                errors.append(ErrorRecord(
                    category="convention",
                    message="print() found in test code; use logging or assertions instead",
                    line=node.lineno,
                    severity=SEVERITY_WEIGHTS["convention"],
                    suggestion="Remove print() or replace with assert/logging",
                ))

    # Check for setup functions without @pytest.fixture
    decorators_source = code  # check raw text for decorator presence
    for f in functions:
        if f.name in ("setup", "setup_method", "setup_class", "setUp"):
            has_fixture_decorator = any(
                (isinstance(d, ast.Attribute) and d.attr == "fixture")
                or (isinstance(d, ast.Name) and d.id == "fixture")
                for d in f.decorator_list
            )
            if not has_fixture_decorator:
                errors.append(ErrorRecord(
                    category="convention",
                    message=f"'{f.name}' found without @pytest.fixture decorator",
                    line=f.lineno,
                    severity=SEVERITY_WEIGHTS["convention"],
                    suggestion="Use @pytest.fixture for setup functions",
                ))

    return errors


# ---------------------------------------------------------------------------
# Checker: semantic
# ---------------------------------------------------------------------------
def check_semantic(code: str) -> list[ErrorRecord]:
    """Check for logical errors in test code."""
    if not _can_parse(code):
        return []

    tree = ast.parse(code)
    errors = []

    # Find test functions
    test_funcs = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
    ]

    for func in test_funcs:
        # Check for assertions
        has_assert = any(isinstance(n, ast.Assert) for n in ast.walk(func))
        has_pytest_raises = any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "raises"
            for n in ast.walk(func)
        )
        if not has_assert and not has_pytest_raises:
            errors.append(ErrorRecord(
                category="semantic",
                message=f"Test function '{func.name}' has no assertions",
                line=func.lineno,
                severity=SEVERITY_WEIGHTS["semantic"],
                suggestion="Add assert statements to validate behavior",
            ))

    # Check for driver resource leaks
    creates_driver = False
    quits_driver = False
    has_try_finally = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            # Check for webdriver instantiation
            if isinstance(node.func, ast.Attribute):
                if (isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "webdriver"):
                    creates_driver = True
                # Check for driver.quit() / driver.close()
                if node.func.attr in ("quit", "close"):
                    quits_driver = True
        if isinstance(node, ast.Try) and node.finalbody:
            has_try_finally = True

    if creates_driver and not quits_driver:
        errors.append(ErrorRecord(
            category="semantic",
            message="WebDriver created but never quit/closed (resource leak)",
            severity=SEVERITY_WEIGHTS["semantic"],
            suggestion="Add driver.quit() in a finally block",
        ))

    # Check for time.sleep usage
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if (isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "time"
                    and node.func.attr == "sleep"):
                errors.append(ErrorRecord(
                    category="semantic",
                    message="time.sleep() used instead of explicit waits",
                    line=node.lineno,
                    severity=SEVERITY_WEIGHTS["semantic"],
                    suggestion="Use WebDriverWait or playwright wait_for methods",
                ))

    # Check for bare except clauses
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            errors.append(ErrorRecord(
                category="semantic",
                message="Bare except clause found (catches all exceptions including SystemExit)",
                line=node.lineno,
                severity=SEVERITY_WEIGHTS["semantic"],
                suggestion="Use 'except Exception:' instead",
            ))

    return errors


# ---------------------------------------------------------------------------
# Checker: style
# ---------------------------------------------------------------------------
def check_style(code: str) -> list[ErrorRecord]:
    """Check PEP 8 style issues (line-based, no AST needed)."""
    errors = []
    lines = code.split("\n")

    for i, line in enumerate(lines, start=1):
        # Line length > 120
        if len(line) > 120:
            errors.append(ErrorRecord(
                category="style",
                message=f"Line {i} exceeds 120 characters ({len(line)} chars)",
                line=i,
                severity=SEVERITY_WEIGHTS["style"],
                suggestion="Break line into multiple lines",
            ))

        # Trailing whitespace
        if line != line.rstrip() and line.strip():
            errors.append(ErrorRecord(
                category="style",
                message=f"Trailing whitespace on line {i}",
                line=i,
                severity=SEVERITY_WEIGHTS["style"],
                suggestion="Remove trailing whitespace",
            ))

    # Multiple blank lines (more than 2 consecutive)
    blank_count = 0
    for i, line in enumerate(lines, start=1):
        if not line.strip():
            blank_count += 1
            if blank_count > 2:
                errors.append(ErrorRecord(
                    category="style",
                    message=f"More than 2 consecutive blank lines at line {i}",
                    line=i,
                    severity=SEVERITY_WEIGHTS["style"],
                    suggestion="Reduce to at most 2 blank lines",
                ))
        else:
            blank_count = 0

    # Missing docstrings on test functions (only if code parses)
    if _can_parse(code):
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                if not (node.body
                        and isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)):
                    errors.append(ErrorRecord(
                        category="style",
                        message=f"Test function '{node.name}' missing docstring",
                        line=node.lineno,
                        severity=SEVERITY_WEIGHTS["style"],
                        suggestion="Add a docstring describing what the test verifies",
                    ))

    return errors


# ---------------------------------------------------------------------------
# Main validate function
# ---------------------------------------------------------------------------
def validate(code: str) -> ValidationResult:
    """
    Run all 5 checkers and aggregate results.

    If syntax errors exist, AST-dependent checks are skipped (import,
    convention, semantic) but style checks still run.
    """
    all_errors: list[ErrorRecord] = []

    syntax_errors = check_syntax(code)
    all_errors.extend(syntax_errors)

    if not syntax_errors:
        all_errors.extend(check_imports(code))
        all_errors.extend(check_conventions(code))
        all_errors.extend(check_semantic(code))

    all_errors.extend(check_style(code))

    result = ValidationResult(code=code, errors=all_errors)

    logger.debug(
        "Validation: %d errors (%s)",
        len(all_errors),
        result.error_counts,
    )

    return result
