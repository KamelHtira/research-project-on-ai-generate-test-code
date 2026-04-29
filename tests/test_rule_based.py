"""
Unit tests for correctors/rule_based.py.

Tests each fix method with representative broken code samples.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from correctors.rule_based import RuleBasedCorrector, CorrectionResult, IMPORT_MAP
from validator import validate, ErrorRecord


@pytest.fixture
def corrector():
    return RuleBasedCorrector()


# --- Import Map ---

class TestImportMap:
    def test_has_common_entries(self):
        assert "webdriver" in IMPORT_MAP
        assert "By" in IMPORT_MAP
        assert "pytest" in IMPORT_MAP
        assert "WebDriverWait" in IMPORT_MAP

    def test_ec_alias(self):
        assert "EC" in IMPORT_MAP
        assert "expected_conditions" in IMPORT_MAP


# --- Fix Missing Imports ---

class TestFixMissingImports:
    def test_adds_webdriver_import(self, corrector):
        code = "def test_example():\n    driver = webdriver.Chrome()\n"
        errors = [ErrorRecord(category="import", message="Undefined name 'webdriver'", line=2, severity="error")]
        result, fixes = corrector.fix_missing_imports(code, errors)
        assert "from selenium import webdriver" in result
        assert len(fixes) == 1

    def test_no_duplicate_imports(self, corrector):
        code = "from selenium import webdriver\ndef test_example():\n    driver = webdriver.Chrome()\n"
        errors = [ErrorRecord(category="import", message="Undefined name 'webdriver'", line=2, severity="error")]
        result, fixes = corrector.fix_missing_imports(code, errors)
        assert result.count("from selenium import webdriver") == 1
        assert len(fixes) == 0

    def test_adds_multiple_imports(self, corrector):
        code = "def test_example():\n    driver = webdriver.Chrome()\n    By.ID\n"
        errors = [
            ErrorRecord(category="import", message="Undefined name 'webdriver'", line=2, severity="error"),
            ErrorRecord(category="import", message="Undefined name 'By'", line=3, severity="error"),
        ]
        result, fixes = corrector.fix_missing_imports(code, errors)
        assert "from selenium import webdriver" in result
        assert "from selenium.webdriver.common.by import By" in result
        assert len(fixes) == 2

    def test_no_import_errors_returns_unchanged(self, corrector):
        code = "def test_ok():\n    pass\n"
        errors = [ErrorRecord(category="style", message="some style issue", line=1, severity="warning")]
        result, fixes = corrector.fix_missing_imports(code, errors)
        assert result == code
        assert fixes == []

    def test_inserts_after_existing_imports(self, corrector):
        code = "import pytest\n\ndef test_example():\n    driver = webdriver.Chrome()\n"
        errors = [ErrorRecord(category="import", message="Undefined name 'webdriver'", line=3, severity="error")]
        result, fixes = corrector.fix_missing_imports(code, errors)
        lines = result.split("\n")
        pytest_idx = next(i for i, l in enumerate(lines) if "import pytest" in l)
        webdriver_idx = next(i for i, l in enumerate(lines) if "from selenium import webdriver" in l)
        assert webdriver_idx > pytest_idx


# --- Fix Naming Conventions ---

class TestFixNamingConventions:
    def test_renames_function_to_test_prefix(self, corrector):
        code = "def login_check():\n    assert True\n"
        errors = [ErrorRecord(
            category="convention",
            message="Function 'login_check' contains assertions but doesn't start with test_",
            line=1, severity="warning",
        )]
        result, fixes = corrector.fix_naming_conventions(code, errors)
        assert "def test_login_check" in result
        assert len(fixes) == 1

    def test_renames_class_to_test_prefix(self, corrector):
        code = "class LoginTests:\n    def test_login(self):\n        assert True\n"
        errors = [ErrorRecord(
            category="convention",
            message="Class 'LoginTests' doesn't start with Test",
            line=1, severity="warning",
        )]
        result, fixes = corrector.fix_naming_conventions(code, errors)
        assert "class TestLoginTests" in result

    def test_no_test_function_found(self, corrector):
        code = "def check_login():\n    pass\n"
        errors = [ErrorRecord(
            category="convention",
            message="No test function found",
            line=0, severity="warning",
        )]
        result, fixes = corrector.fix_naming_conventions(code, errors)
        assert "def test_check_login" in result


# --- Fix Missing Assertions ---

class TestFixMissingAssertions:
    def test_adds_assertion_to_driver_test(self, corrector):
        code = (
            "def test_login():\n"
            "    driver = webdriver.Chrome()\n"
            "    driver.get('http://example.com')\n"
        )
        errors = [ErrorRecord(
            category="semantic",
            message="Test function 'test_login' has no assertion",
            line=1, severity="warning",
        )]
        result, fixes = corrector.fix_missing_assertions(code, errors)
        assert "assert" in result
        assert "driver.title" in result
        assert len(fixes) == 1

    def test_adds_generic_assertion_when_no_context(self, corrector):
        code = "def test_simple():\n    x = 1\n"
        errors = [ErrorRecord(
            category="semantic",
            message="Test function 'test_simple' has no assertion",
            line=1, severity="warning",
        )]
        result, fixes = corrector.fix_missing_assertions(code, errors)
        assert "assert True" in result

    def test_no_assertion_errors_returns_unchanged(self, corrector):
        code = "def test_ok():\n    assert True\n"
        errors = [ErrorRecord(category="style", message="trailing whitespace", line=1, severity="info")]
        result, fixes = corrector.fix_missing_assertions(code, errors)
        assert result == code
        assert fixes == []


# --- Fix Resource Leaks ---

class TestFixResourceLeaks:
    def test_wraps_driver_in_try_finally(self, corrector):
        code = (
            "def test_page():\n"
            "    driver = webdriver.Chrome()\n"
            "    driver.get('http://example.com')\n"
            "    assert driver.title\n"
        )
        errors = [ErrorRecord(
            category="semantic",
            message="Possible resource leak: driver created but no quit/close",
            line=2, severity="warning",
        )]
        result, fixes = corrector.fix_resource_leaks(code, errors)
        assert "try:" in result
        assert "finally:" in result
        assert "driver.quit()" in result
        assert len(fixes) == 1

    def test_skips_if_already_has_finally(self, corrector):
        code = (
            "def test_page():\n"
            "    driver = webdriver.Chrome()\n"
            "    try:\n"
            "        driver.get('http://example.com')\n"
            "    finally:\n"
            "        driver.quit()\n"
        )
        errors = [ErrorRecord(
            category="semantic",
            message="Possible resource leak: driver created but no quit/close",
            line=2, severity="warning",
        )]
        result, fixes = corrector.fix_resource_leaks(code, errors)
        assert fixes == []


# --- Fix Sleep to Wait ---

class TestFixSleepToWait:
    def test_replaces_sleep_with_wait(self, corrector):
        code = (
            "import time\n"
            "def test_wait():\n"
            "    time.sleep(5)\n"
        )
        errors = [ErrorRecord(
            category="semantic",
            message="time.sleep() used instead of explicit wait",
            line=3, severity="warning",
        )]
        result, fixes = corrector.fix_sleep_to_wait(code, errors)
        assert "time.sleep" not in result
        assert "WebDriverWait" in result
        assert len(fixes) == 1

    def test_removes_import_time_when_unused(self, corrector):
        code = (
            "import time\n"
            "def test_wait():\n"
            "    time.sleep(3)\n"
        )
        errors = [ErrorRecord(
            category="semantic",
            message="time.sleep() used instead of explicit wait",
            line=3, severity="warning",
        )]
        result, fixes = corrector.fix_sleep_to_wait(code, errors)
        assert "import time" not in result


# --- Fix Bare Except ---

class TestFixBareExcept:
    def test_replaces_bare_except(self, corrector):
        code = (
            "def test_err():\n"
            "    try:\n"
            "        x = 1\n"
            "    except:\n"
            "        pass\n"
        )
        errors = [ErrorRecord(
            category="semantic",
            message="Bare except used",
            line=4, severity="warning",
        )]
        result, fixes = corrector.fix_bare_except(code, errors)
        assert "except Exception:" in result
        assert len(fixes) == 1


# --- Fix Style Issues ---

class TestFixStyleIssues:
    def test_removes_trailing_whitespace(self, corrector):
        code = "def test_ok():   \n    assert True   \n"
        errors = [ErrorRecord(
            category="style",
            message="Trailing whitespace",
            line=1, severity="info",
        )]
        result, fixes = corrector.fix_style_issues(code, errors)
        for line in result.split("\n"):
            if line:
                assert line == line.rstrip()

    def test_adds_docstring(self, corrector):
        code = "def test_login():\n    assert True\n"
        errors = [ErrorRecord(
            category="style",
            message="Missing docstring in test function",
            line=1, severity="info",
        )]
        result, fixes = corrector.fix_style_issues(code, errors)
        assert '"""' in result
        assert "login" in result.lower()

    def test_reduces_blank_lines(self, corrector):
        code = "import pytest\n\n\n\n\ndef test_ok():\n    pass\n"
        errors = [ErrorRecord(
            category="style",
            message="Too many blank lines",
            line=3, severity="info",
        )]
        result, fixes = corrector.fix_style_issues(code, errors)
        # 2 blank lines = 3 newlines, but 4+ newlines means 3+ blank lines (too many)
        assert "\n\n\n\n" not in result


# --- Full correct() Method ---

class TestRuleBasedCorrectFull:
    def test_returns_correction_result(self, corrector):
        code = "def test_example():\n    assert True\n"
        validation = validate(code)
        result = corrector.correct(code, validation)
        assert isinstance(result, CorrectionResult)
        assert result.strategy == "rule_based"

    def test_reduces_errors_on_broken_code(self, corrector):
        code = (
            "def login_test():\n"
            "    driver = webdriver.Chrome()\n"
            "    driver.get('http://example.com')\n"
        )
        validation = validate(code)
        result = corrector.correct(code, validation)
        assert result.errors_after <= result.errors_before
        assert len(result.applied_fixes) > 0

    def test_clean_code_unchanged(self, corrector):
        code = (
            "from selenium import webdriver\n"
            "from selenium.webdriver.common.by import By\n\n\n"
            "def test_page_title():\n"
            '    """Test page title."""\n'
            "    driver = webdriver.Chrome()\n"
            "    try:\n"
            "        driver.get('http://example.com')\n"
            "        assert driver.title\n"
            "    finally:\n"
            "        driver.quit()\n"
        )
        validation = validate(code)
        result = corrector.correct(code, validation)
        assert result.errors_after <= result.errors_before

    def test_correction_result_dataclass(self):
        result = CorrectionResult(
            original_code="original",
            corrected_code="corrected",
            applied_fixes=["fix1"],
            errors_before=3,
            errors_after=1,
        )
        assert result.strategy == "rule_based"
        assert result.errors_before == 3
