"""Unit tests for validator.py -- test each checker independently."""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from validator import (
    check_syntax,
    check_imports,
    check_conventions,
    check_semantic,
    check_style,
    validate,
)


# -----------------------------------------------------------------------
# check_syntax
# -----------------------------------------------------------------------
class TestCheckSyntax:
    def test_valid_code_no_errors(self):
        code = "def test_example():\n    assert True"
        assert check_syntax(code) == []

    def test_missing_colon(self):
        code = "def test_example()\n    assert True"
        errors = check_syntax(code)
        assert len(errors) == 1
        assert errors[0].category == "syntax"

    def test_indentation_error(self):
        code = "def test_example():\nassert True"
        errors = check_syntax(code)
        assert len(errors) == 1

    def test_unclosed_parenthesis(self):
        code = "def test_example():\n    print('hello'"
        errors = check_syntax(code)
        assert len(errors) >= 1

    def test_empty_code(self):
        assert check_syntax("") == []

    def test_multiline_valid(self):
        code = (
            "import pytest\n"
            "\n"
            "def test_example():\n"
            "    x = 1\n"
            "    assert x == 1\n"
        )
        assert check_syntax(code) == []


# -----------------------------------------------------------------------
# check_imports
# -----------------------------------------------------------------------
class TestCheckImports:
    def test_missing_webdriver_import(self):
        code = "def test_example():\n    driver = webdriver.Chrome()"
        errors = check_imports(code)
        assert any("webdriver" in e.message for e in errors)

    def test_all_imports_present(self):
        code = (
            "from selenium import webdriver\n"
            "def test_example():\n"
            "    driver = webdriver.Chrome()\n"
        )
        errors = check_imports(code)
        assert len(errors) == 0

    def test_syntax_error_skips_import_check(self):
        code = "def test_example(\n    driver = webdriver.Chrome()"
        errors = check_imports(code)
        assert len(errors) == 0

    def test_missing_pytest_import(self):
        code = (
            "def test_example():\n"
            "    pytest.raises(ValueError)\n"
        )
        errors = check_imports(code)
        assert any("pytest" in e.message for e in errors)

    def test_missing_by_import(self):
        code = (
            "from selenium import webdriver\n"
            "def test_example():\n"
            "    driver = webdriver.Chrome()\n"
            "    el = driver.find_element(By.ID, 'test')\n"
        )
        errors = check_imports(code)
        assert any("By" in e.message for e in errors)


# -----------------------------------------------------------------------
# check_conventions
# -----------------------------------------------------------------------
class TestCheckConventions:
    def test_no_test_function(self):
        code = "def login():\n    pass"
        errors = check_conventions(code)
        assert any("test_" in e.message for e in errors)

    def test_valid_test_function(self):
        code = "def test_login():\n    assert True"
        errors = check_conventions(code)
        assert not any("test_" in e.message and "No test function" in e.message for e in errors)

    def test_print_statement_flagged(self):
        code = "def test_example():\n    print('debug')\n    assert True"
        errors = check_conventions(code)
        assert any("print" in e.message for e in errors)

    def test_class_without_test_prefix(self):
        code = (
            "class LoginTests:\n"
            "    def test_login(self):\n"
            "        assert True\n"
        )
        errors = check_conventions(code)
        assert any("Test" in e.message for e in errors)

    def test_setup_without_fixture_decorator(self):
        code = (
            "def setup():\n"
            "    return 'browser'\n"
        )
        errors = check_conventions(code)
        assert any("fixture" in e.message.lower() for e in errors)

    def test_function_with_assert_but_no_test_prefix(self):
        code = "def login_check():\n    assert True"
        errors = check_conventions(code)
        assert any("login_check" in e.message for e in errors)


# -----------------------------------------------------------------------
# check_semantic
# -----------------------------------------------------------------------
class TestCheckSemantic:
    def test_no_assertion_flagged(self):
        code = "def test_example():\n    x = 1 + 1"
        errors = check_semantic(code)
        assert any("assertion" in e.message.lower() for e in errors)

    def test_with_assertion_ok(self):
        code = "def test_example():\n    assert 1 + 1 == 2"
        errors = check_semantic(code)
        assert not any("assertion" in e.message.lower() for e in errors)

    def test_driver_not_quit_flagged(self):
        code = (
            "from selenium import webdriver\n"
            "def test_example():\n"
            "    driver = webdriver.Chrome()\n"
            "    driver.get('http://example.com')\n"
            "    assert True\n"
        )
        errors = check_semantic(code)
        assert any("quit" in e.message.lower() or "close" in e.message.lower() for e in errors)

    def test_driver_with_quit_ok(self):
        code = (
            "from selenium import webdriver\n"
            "def test_example():\n"
            "    driver = webdriver.Chrome()\n"
            "    try:\n"
            "        driver.get('http://example.com')\n"
            "        assert True\n"
            "    finally:\n"
            "        driver.quit()\n"
        )
        errors = check_semantic(code)
        assert not any("quit" in e.message.lower() for e in errors)

    def test_sleep_flagged(self):
        code = (
            "import time\n"
            "def test_example():\n"
            "    time.sleep(5)\n"
            "    assert True\n"
        )
        errors = check_semantic(code)
        assert any("sleep" in e.message.lower() for e in errors)

    def test_bare_except_flagged(self):
        code = (
            "def test_example():\n"
            "    try:\n"
            "        x = 1\n"
            "    except:\n"
            "        pass\n"
            "    assert True\n"
        )
        errors = check_semantic(code)
        assert any("bare except" in e.message.lower() for e in errors)

    def test_pytest_raises_counts_as_assertion(self):
        code = (
            "import pytest\n"
            "def test_example():\n"
            "    with pytest.raises(ValueError):\n"
            "        int('abc')\n"
        )
        errors = check_semantic(code)
        assert not any("assertion" in e.message.lower() for e in errors)


# -----------------------------------------------------------------------
# check_style
# -----------------------------------------------------------------------
class TestCheckStyle:
    def test_long_line_flagged(self):
        code = "def test_x():\n    x = '" + "a" * 120 + "'"
        errors = check_style(code)
        assert any("120" in e.message or "exceeds" in e.message for e in errors)

    def test_trailing_whitespace_flagged(self):
        code = "def test_x():   \n    assert True"
        errors = check_style(code)
        assert any("whitespace" in e.message.lower() for e in errors)

    def test_excess_blank_lines_flagged(self):
        code = "def test_x():\n    pass\n\n\n\n\ndef test_y():\n    pass"
        errors = check_style(code)
        assert any("blank line" in e.message.lower() for e in errors)

    def test_missing_docstring_flagged(self):
        code = "def test_x():\n    assert True"
        errors = check_style(code)
        assert any("docstring" in e.message.lower() for e in errors)

    def test_has_docstring_ok(self):
        code = 'def test_x():\n    """Test something."""\n    assert True'
        errors = check_style(code)
        assert not any("docstring" in e.message.lower() for e in errors)


# -----------------------------------------------------------------------
# validate (integration)
# -----------------------------------------------------------------------
class TestValidate:
    def test_perfect_code(self):
        code = (
            "import pytest\n"
            "from selenium import webdriver\n"
            "\n"
            "\n"
            "def test_example():\n"
            '    """Test example page title."""\n'
            "    driver = webdriver.Chrome()\n"
            "    try:\n"
            "        driver.get('http://example.com')\n"
            "        assert driver.title\n"
            "    finally:\n"
            "        driver.quit()\n"
        )
        result = validate(code)
        # Should have minimal or no blocking errors
        assert result.is_valid

    def test_syntax_error_skips_ast_checks(self):
        code = "def test_example(\n    assert True"
        result = validate(code)
        # Should have syntax error but no import/convention/semantic errors
        assert result.error_counts["syntax"] >= 1
        assert result.error_counts["import"] == 0
        assert result.error_counts["convention"] == 0
        assert result.error_counts["semantic"] == 0

    def test_multiple_error_types(self):
        code = "def example():\n    driver = webdriver.Chrome()"
        result = validate(code)
        assert len(result.errors) >= 2  # at least import + convention

    def test_weighted_score(self):
        code = "def test_x():\n    pass"
        result = validate(code)
        assert result.weighted_score > 0  # should have at least style errors

    def test_error_counts_dict(self):
        code = "def test_x():\n    assert True"
        result = validate(code)
        counts = result.error_counts
        assert set(counts.keys()) == {"syntax", "import", "convention", "semantic", "style"}
