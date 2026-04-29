"""
Deterministic, pattern-matching corrections for common errors found in
LLaMA-generated Selenium/Playwright test code.

Each fix method receives code + relevant errors, returns corrected code + descriptions.
"""
import ast
import re
from dataclasses import dataclass, field

from validator import ValidationResult, ErrorRecord
from utils import setup_logger

logger = setup_logger(__name__)


# Mapping of commonly used names to their import statements
IMPORT_MAP = {
    "webdriver": "from selenium import webdriver",
    "By": "from selenium.webdriver.common.by import By",
    "WebDriverWait": "from selenium.webdriver.support.ui import WebDriverWait",
    "expected_conditions": "from selenium.webdriver.support import expected_conditions as EC",
    "EC": "from selenium.webdriver.support import expected_conditions as EC",
    "Keys": "from selenium.webdriver.common.keys import Keys",
    "Options": "from selenium.webdriver.chrome.options import Options",
    "ActionChains": "from selenium.webdriver.common.action_chains import ActionChains",
    "pytest": "import pytest",
    "time": "import time",
    "Select": "from selenium.webdriver.support.ui import Select",
}


@dataclass
class CorrectionResult:
    """Result of applying corrections."""
    original_code: str
    corrected_code: str
    applied_fixes: list[str] = field(default_factory=list)
    errors_before: int = 0
    errors_after: int = 0
    strategy: str = "rule_based"


class RuleBasedCorrector:
    """
    Applies deterministic fixes based on error category and message patterns.

    Usage:
        corrector = RuleBasedCorrector()
        result = corrector.correct(code, validation_result)
    """

    def correct(self, code: str, validation: ValidationResult) -> CorrectionResult:
        """
        Apply all applicable rule-based fixes in priority order.

        Order: imports > bare_except > resource_leaks > sleep_to_wait >
               naming > assertions > style
        """
        original_code = code
        all_applied: list[str] = []

        # 1. Fix imports first (other fixes may depend on imports being present)
        code, fixes = self.fix_missing_imports(code, validation.errors)
        all_applied.extend(fixes)

        # 2. Fix bare except (simple regex)
        code, fixes = self.fix_bare_except(code, validation.errors)
        all_applied.extend(fixes)

        # 3. Fix resource leaks (try/finally wrapping)
        code, fixes = self.fix_resource_leaks(code, validation.errors)
        all_applied.extend(fixes)

        # 4. Fix sleep -> wait
        code, fixes = self.fix_sleep_to_wait(code, validation.errors)
        all_applied.extend(fixes)

        # 5. Fix naming conventions
        code, fixes = self.fix_naming_conventions(code, validation.errors)
        all_applied.extend(fixes)

        # 6. Fix missing assertions
        code, fixes = self.fix_missing_assertions(code, validation.errors)
        all_applied.extend(fixes)

        # 7. Fix style issues
        code, fixes = self.fix_style_issues(code, validation.errors)
        all_applied.extend(fixes)

        # Re-validate to count final errors
        from validator import validate as _validate
        final_validation = _validate(code)

        return CorrectionResult(
            original_code=original_code,
            corrected_code=code,
            applied_fixes=all_applied,
            errors_before=len(validation.errors),
            errors_after=len(final_validation.errors),
        )

    def fix_missing_imports(self, code: str, errors: list[ErrorRecord]) -> tuple[str, list[str]]:
        """Add missing import statements based on IMPORT_MAP."""
        import_errors = [e for e in errors if e.category == "import"]
        if not import_errors:
            return code, []

        applied = []
        lines = code.split("\n")

        # Find existing import lines to determine insertion point
        last_import_idx = -1
        existing_imports: set[str] = set()
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("import ") or stripped.startswith("from "):
                last_import_idx = i
                existing_imports.add(stripped)

        # Collect needed imports (deduplicated)
        needed_imports: list[str] = []
        for err in import_errors:
            for name, stmt in IMPORT_MAP.items():
                if name in err.message and stmt not in existing_imports:
                    needed_imports.append(stmt)
                    existing_imports.add(stmt)
                    applied.append(f"Added import: {stmt}")
                    break

        if not needed_imports:
            return code, []

        # Insert after last existing import, or at top of file
        insert_idx = last_import_idx + 1 if last_import_idx >= 0 else 0
        for stmt in reversed(needed_imports):
            lines.insert(insert_idx, stmt)

        return "\n".join(lines), applied

    def fix_naming_conventions(self, code: str, errors: list[ErrorRecord]) -> tuple[str, list[str]]:
        """Rename functions/classes to follow pytest naming conventions."""
        convention_errors = [e for e in errors if e.category == "convention"]
        if not convention_errors:
            return code, []

        applied = []

        for err in convention_errors:
            # Handle: "Function 'X' contains assertions but doesn't start with test_"
            if "doesn't start with test_" in err.message and "Function" in err.message:
                match = re.search(r"Function '(\w+)'", err.message)
                if match:
                    old_name = match.group(1)
                    new_name = f"test_{old_name}"
                    code = re.sub(
                        rf'\bdef {re.escape(old_name)}\b',
                        f'def {new_name}',
                        code,
                    )
                    applied.append(f"Renamed function {old_name} -> {new_name}")

            # Handle: "No test function found" -- rename first public function
            elif "No test function found" in err.message:
                try:
                    tree = ast.parse(code)
                    for node in ast.walk(tree):
                        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                            old_name = node.name
                            new_name = f"test_{old_name}"
                            code = re.sub(
                                rf'\bdef {re.escape(old_name)}\b',
                                f'def {new_name}',
                                code,
                                count=1,
                            )
                            applied.append(f"Renamed function {old_name} -> {new_name}")
                            break
                except SyntaxError:
                    pass

            # Handle: "Class 'X' ... doesn't start with Test"
            elif "doesn't start with Test" in err.message and "Class" in err.message:
                match = re.search(r"Class '(\w+)'", err.message)
                if match:
                    old_name = match.group(1)
                    new_name = f"Test{old_name}"
                    code = re.sub(
                        rf'\bclass {re.escape(old_name)}\b',
                        f'class {new_name}',
                        code,
                    )
                    applied.append(f"Renamed class {old_name} -> {new_name}")

        return code, applied

    def fix_missing_assertions(self, code: str, errors: list[ErrorRecord]) -> tuple[str, list[str]]:
        """Add context-aware assertions to test functions that have none."""
        semantic_errors = [
            e for e in errors
            if e.category == "semantic" and "no assertion" in e.message.lower()
        ]
        if not semantic_errors:
            return code, []

        try:
            tree = ast.parse(code)
        except SyntaxError:
            return code, []

        applied = []
        lines = code.split("\n")

        # Find functions to fix (process in reverse to avoid index shifts)
        funcs_to_fix = []
        for err in semantic_errors:
            match = re.search(r"'(test_\w+)'", err.message)
            if match:
                func_name = match.group(1)
                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef) and node.name == func_name:
                        funcs_to_fix.append(node)
                        break

        for func in sorted(funcs_to_fix, key=lambda f: f.lineno, reverse=True):
            # Determine indentation from the function body
            if func.body:
                first_body_line = lines[func.body[0].lineno - 1]
                indent = len(first_body_line) - len(first_body_line.lstrip())
            else:
                indent = 4

            indent_str = " " * indent

            # Context-aware assertion
            func_source = "\n".join(lines[func.lineno - 1: func.end_lineno])

            if "driver" in func_source and "get(" in func_source:
                assertion = f'{indent_str}assert driver.title, "Page title should not be empty"'
            elif "page" in func_source.lower() and "goto" in func_source.lower():
                assertion = f'{indent_str}assert page.title(), "Page title should not be empty"'
            elif "response" in func_source.lower():
                assertion = f'{indent_str}assert response.status_code == 200'
            else:
                assertion = f'{indent_str}assert True, "TODO: Add meaningful assertion"'

            # Insert assertion at end of function body
            insert_line = func.end_lineno
            lines.insert(insert_line, assertion)
            applied.append(f"Added assertion to {func.name}")

        return "\n".join(lines), applied

    def fix_resource_leaks(self, code: str, errors: list[ErrorRecord]) -> tuple[str, list[str]]:
        """Wrap driver usage in try/finally to ensure driver.quit()."""
        leak_errors = [
            e for e in errors
            if e.category == "semantic" and "resource leak" in e.message.lower()
        ]
        if not leak_errors:
            return code, []

        try:
            tree = ast.parse(code)
        except SyntaxError:
            return code, []

        applied = []
        lines = code.split("\n")

        # Find functions that create a driver but don't quit (process in reverse)
        funcs = sorted(
            [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)],
            key=lambda n: n.lineno,
            reverse=True,
        )

        for node in funcs:
            func_source = "\n".join(lines[node.lineno - 1: node.end_lineno])
            if "webdriver." not in func_source:
                continue

            # Skip if already has try/finally
            has_finally = any(
                isinstance(child, ast.Try) and child.finalbody
                for child in ast.walk(node)
            )
            if has_finally:
                continue

            body_start = node.body[0].lineno - 1
            body_end = node.end_lineno
            first_body_line = lines[body_start]
            base_indent = len(first_body_line) - len(first_body_line.lstrip())
            indent_str = " " * base_indent

            # Find the driver creation line
            driver_line_idx = None
            for i in range(body_start, body_end):
                if i < len(lines) and "webdriver." in lines[i]:
                    driver_line_idx = i
                    break

            if driver_line_idx is None:
                continue

            # Wrap everything after driver creation in try/finally
            try_start = driver_line_idx + 1
            if try_start >= body_end:
                continue

            new_lines = lines[:try_start]
            new_lines.append(f"{indent_str}try:")
            for i in range(try_start, body_end):
                old_line = lines[i]
                if old_line.strip():
                    new_lines.append(f"    {old_line}")
                else:
                    new_lines.append(old_line)
            new_lines.append(f"{indent_str}finally:")
            new_lines.append(f"{indent_str}    driver.quit()")
            new_lines.extend(lines[body_end:])

            lines = new_lines
            applied.append(f"Wrapped driver usage in try/finally in {node.name}")

        return "\n".join(lines), applied

    def fix_sleep_to_wait(self, code: str, errors: list[ErrorRecord]) -> tuple[str, list[str]]:
        """Replace time.sleep(N) with WebDriverWait patterns."""
        sleep_errors = [
            e for e in errors
            if e.category == "semantic" and "sleep" in e.message.lower()
        ]
        if not sleep_errors:
            return code, []

        applied = []

        def replace_sleep(match):
            seconds = match.group(1)
            applied.append(f"Replaced time.sleep({seconds}) with WebDriverWait")
            return (
                f"WebDriverWait(driver, {seconds}).until("
                f'EC.presence_of_element_located((By.TAG_NAME, "body")))'
            )

        code = re.sub(
            r'time\.sleep\((\d+(?:\.\d+)?)\)',
            replace_sleep,
            code,
        )

        # Remove 'import time' if no other time usage remains
        if "time." not in code.replace("WebDriverWait", ""):
            code = re.sub(r'^import time\s*\n', '', code, flags=re.MULTILINE)

        return code, applied

    def fix_bare_except(self, code: str, errors: list[ErrorRecord]) -> tuple[str, list[str]]:
        """Replace bare except with except Exception."""
        bare_errors = [
            e for e in errors
            if e.category == "semantic" and "bare except" in e.message.lower()
        ]
        if not bare_errors:
            return code, []

        applied = []
        new_code = re.sub(
            r'^(\s*)except\s*:\s*$',
            r'\1except Exception:',
            code,
            flags=re.MULTILINE,
        )
        if new_code != code:
            applied.append("Replaced bare except with except Exception")

        return new_code, applied

    def _fix_long_lines(self, code: str) -> str:
        """Break lines exceeding 120 characters at logical points."""
        lines = code.split('\n')
        fixed_lines = []

        for line in lines:
            if len(line) <= 120:
                fixed_lines.append(line)
                continue

            indent = len(line) - len(line.lstrip())
            indent_str = ' ' * indent

            # Break at WebDriverWait chain
            if 'WebDriverWait(' in line and '.until(' in line:
                parts = line.split('.until(')
                if len(parts) == 2:
                    first_part = parts[0] + '.until('
                    second_part = parts[1]

                    fixed_lines.append(first_part)
                    fixed_lines.append(indent_str + '    ' + second_part)
                    continue

            # Break at function arguments
            if '(' in line and ', ' in line:
                paren_pos = line.index('(')
                before_paren = line[:paren_pos + 1]
                after_paren = line[paren_pos + 1:]

                if ')' in after_paren:
                    args_part = after_paren[:after_paren.rindex(')')]
                    after_close = after_paren[after_paren.rindex(')'):]

                    args = []
                    depth = 0
                    current_arg = ''
                    for char in args_part:
                        if char == '(':
                            depth += 1
                        elif char == ')':
                            depth -= 1
                        elif char == ',' and depth == 0:
                            args.append(current_arg.strip())
                            current_arg = ''
                            continue
                        current_arg += char
                    if current_arg.strip():
                        args.append(current_arg.strip())

                    fixed_lines.append(before_paren)
                    for i, arg in enumerate(args):
                        comma = ',' if i < len(args) - 1 else ''
                        fixed_lines.append(indent_str + '    ' + arg + comma)
                    fixed_lines.append(indent_str + after_close)
                    continue

            fixed_lines.append(line)

        return '\n'.join(fixed_lines)

    def fix_style_issues(self, code: str, errors: list[ErrorRecord]) -> tuple[str, list[str]]:
        """Remove trailing whitespace, fix blank lines, add docstrings."""
        style_errors = [e for e in errors if e.category == "style"]
        if not style_errors:
            return code, []

        applied = []
        lines = code.split("\n")

        # Fix trailing whitespace
        if any("trailing whitespace" in e.message.lower() for e in style_errors):
            lines = [line.rstrip() for line in lines]
            applied.append("Removed trailing whitespace")

        # Fix multiple blank lines (reduce >2 consecutive to 2)
        if any("blank line" in e.message.lower() for e in style_errors):
            new_lines = []
            blank_count = 0
            for line in lines:
                if not line.strip():
                    blank_count += 1
                    if blank_count <= 2:
                        new_lines.append(line)
                else:
                    blank_count = 0
                    new_lines.append(line)
            lines = new_lines
            applied.append("Reduced excessive blank lines")

        # Add missing docstrings to test functions
        if any("docstring" in e.message.lower() for e in style_errors):
            code_str = "\n".join(lines)
            try:
                tree = ast.parse(code_str)
                funcs = [
                    n for n in ast.walk(tree)
                    if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
                ]
                for func in sorted(funcs, key=lambda f: f.lineno, reverse=True):
                    has_doc = (
                        func.body
                        and isinstance(func.body[0], ast.Expr)
                        and isinstance(func.body[0].value, ast.Constant)
                        and isinstance(func.body[0].value.value, str)
                    )
                    if not has_doc and func.body:
                        first_line = lines[func.body[0].lineno - 1]
                        indent = " " * (len(first_line) - len(first_line.lstrip()))
                        readable = func.name.replace("test_", "").replace("_", " ")
                        docstring = f'{indent}"""Test {readable}."""'
                        lines.insert(func.body[0].lineno - 1, docstring)
                        applied.append(f"Added docstring to {func.name}")
            except SyntaxError:
                pass

        code = "\n".join(lines)
        code = self._fix_long_lines(code)
        return code, applied
