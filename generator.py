"""
Uses Ollama Python library to generate pytest-style test code
(Selenium/Playwright) via LLaMA 3.1:8b.
"""
import ollama

from config import (
    MODEL_NAME,
    GENERATION_TEMPERATURE,
    GENERATION_MAX_TOKENS,
    GENERATED_DIR,
)
from utils import extract_code_from_markdown, setup_logger, save_code, save_json, timestamp_id

logger = setup_logger(__name__)


# ---------------------------------------------------------------------------
# Test descriptions covering diverse UI automation scenarios
# ---------------------------------------------------------------------------
TEST_DESCRIPTIONS = [
    # --- Simple (login / basic navigation) ---
    {"id": 1, "category": "login", "complexity": "simple", "framework": "selenium",
     "description": "Test user login with valid credentials on a demo website using Selenium"},
    {"id": 2, "category": "login", "complexity": "simple", "framework": "selenium",
     "description": "Test login with invalid password and verify error message is displayed"},
    {"id": 3, "category": "login", "complexity": "simple", "framework": "playwright",
     "description": "Test user login with valid credentials using Playwright sync API"},
    {"id": 4, "category": "navigation", "complexity": "simple", "framework": "selenium",
     "description": "Test clicking navigation menu links and verifying page titles change"},
    {"id": 5, "category": "navigation", "complexity": "simple", "framework": "selenium",
     "description": "Test that clicking the logo redirects to the homepage"},

    # --- Simple (forms) ---
    {"id": 6, "category": "form", "complexity": "simple", "framework": "selenium",
     "description": "Test submitting a contact form with all required fields filled"},
    {"id": 7, "category": "form", "complexity": "simple", "framework": "selenium",
     "description": "Test form validation by submitting empty required fields and checking error messages"},
    {"id": 8, "category": "form", "complexity": "simple", "framework": "playwright",
     "description": "Test filling and submitting a registration form using Playwright"},
    {"id": 9, "category": "form", "complexity": "simple", "framework": "selenium",
     "description": "Test selecting an option from a dropdown menu and verifying the selection"},
    {"id": 10, "category": "form", "complexity": "simple", "framework": "selenium",
     "description": "Test uploading a file through a file input and verifying the upload succeeded"},

    # --- Medium (data-driven / parametrized) ---
    {"id": 11, "category": "data_driven", "complexity": "medium", "framework": "selenium",
     "description": "Test login with multiple sets of credentials using pytest.mark.parametrize"},
    {"id": 12, "category": "data_driven", "complexity": "medium", "framework": "selenium",
     "description": "Test search functionality with multiple queries and verify result counts using parametrize"},
    {"id": 13, "category": "data_driven", "complexity": "medium", "framework": "playwright",
     "description": "Test form submission with various invalid inputs using parametrized test data"},

    # --- Medium (waits / dynamic content) ---
    {"id": 14, "category": "wait_handling", "complexity": "medium", "framework": "selenium",
     "description": "Test loading dynamic content with explicit WebDriverWait and expected_conditions"},
    {"id": 15, "category": "wait_handling", "complexity": "medium", "framework": "selenium",
     "description": "Test waiting for an AJAX spinner to disappear before asserting content"},
    {"id": 16, "category": "wait_handling", "complexity": "medium", "framework": "playwright",
     "description": "Test waiting for a network response before checking page content using Playwright"},

    # --- Medium (assertions / verification) ---
    {"id": 17, "category": "assertions", "complexity": "medium", "framework": "selenium",
     "description": "Test that a success toast notification appears after form submission"},
    {"id": 18, "category": "assertions", "complexity": "medium", "framework": "selenium",
     "description": "Test that a table displays the correct number of rows after filtering"},
    {"id": 19, "category": "assertions", "complexity": "medium", "framework": "selenium",
     "description": "Test that URL changes correctly after clicking a link"},

    # --- Medium (fixtures) ---
    {"id": 20, "category": "fixtures", "complexity": "medium", "framework": "selenium",
     "description": "Test using a pytest fixture that sets up and tears down a Selenium WebDriver"},
    {"id": 21, "category": "fixtures", "complexity": "medium", "framework": "playwright",
     "description": "Test using a pytest fixture for Playwright browser context setup and teardown"},
    {"id": 22, "category": "fixtures", "complexity": "medium", "framework": "selenium",
     "description": "Test using a session-scoped fixture for browser reuse across multiple tests"},

    # --- Complex (error handling) ---
    {"id": 23, "category": "error_handling", "complexity": "complex", "framework": "selenium",
     "description": "Test handling element not found exception with proper error messages"},
    {"id": 24, "category": "error_handling", "complexity": "complex", "framework": "selenium",
     "description": "Test timeout handling when an element takes too long to appear"},
    {"id": 25, "category": "error_handling", "complexity": "complex", "framework": "selenium",
     "description": "Test retry logic for flaky element interactions using a custom retry decorator"},

    # --- Complex (page object pattern) ---
    {"id": 26, "category": "page_object", "complexity": "complex", "framework": "selenium",
     "description": "Test login using a Page Object Model pattern with LoginPage class"},
    {"id": 27, "category": "page_object", "complexity": "complex", "framework": "selenium",
     "description": "Test shopping cart flow using Page Object classes for ProductPage and CartPage"},
    {"id": 28, "category": "page_object", "complexity": "complex", "framework": "playwright",
     "description": "Test multi-page navigation using Page Object pattern with Playwright"},

    # --- Complex (API + UI combined) ---
    {"id": 29, "category": "api_integration", "complexity": "complex", "framework": "selenium",
     "description": "Test creating a user via API, then logging in via UI and verifying the dashboard"},
    {"id": 30, "category": "api_integration", "complexity": "complex", "framework": "selenium",
     "description": "Test deleting an item via API and verifying it disappears from the UI"},

    # --- Complex (multi-step flows) ---
    {"id": 31, "category": "workflow", "complexity": "complex", "framework": "selenium",
     "description": "Test complete e-commerce checkout flow: add to cart, fill shipping, confirm order"},
    {"id": 32, "category": "workflow", "complexity": "complex", "framework": "selenium",
     "description": "Test multi-step registration wizard with back and next navigation"},
    {"id": 33, "category": "workflow", "complexity": "complex", "framework": "playwright",
     "description": "Test drag-and-drop reordering of list items and verifying the new order"},

    # --- Additional variety ---
    {"id": 34, "category": "accessibility", "complexity": "medium", "framework": "selenium",
     "description": "Test that all images have alt attributes and all form inputs have labels"},
    {"id": 35, "category": "responsive", "complexity": "medium", "framework": "selenium",
     "description": "Test that a navigation menu collapses into a hamburger menu on mobile viewport"},
    {"id": 36, "category": "authentication", "complexity": "complex", "framework": "selenium",
     "description": "Test session expiration by verifying redirect to login after timeout"},
    {"id": 37, "category": "search", "complexity": "simple", "framework": "selenium",
     "description": "Test search bar by entering a query and verifying results contain the search term"},
    {"id": 38, "category": "pagination", "complexity": "medium", "framework": "selenium",
     "description": "Test pagination controls: next, previous, specific page number navigation"},
    {"id": 39, "category": "modal", "complexity": "medium", "framework": "selenium",
     "description": "Test opening a modal dialog, interacting with its contents, and closing it"},
    {"id": 40, "category": "keyboard", "complexity": "medium", "framework": "selenium",
     "description": "Test keyboard navigation: Tab through form fields and submit with Enter key"},

    # --- IDs 41-50: Additional login/auth ---
    {"id": 41, "category": "login", "complexity": "simple", "framework": "selenium",
     "description": "Test login with empty username and password fields shows validation errors"},
    {"id": 42, "category": "login", "complexity": "medium", "framework": "selenium",
     "description": "Test remember me checkbox persists login session after browser restart"},
    {"id": 43, "category": "authentication", "complexity": "complex", "framework": "selenium",
     "description": "Test OAuth login flow by clicking social login button and verifying redirect"},
    {"id": 44, "category": "authentication", "complexity": "medium", "framework": "playwright",
     "description": "Test password reset flow by requesting reset email and verifying confirmation page"},
    {"id": 45, "category": "login", "complexity": "simple", "framework": "playwright",
     "description": "Test that locked account shows appropriate lockout message after failed attempts"},
    {"id": 46, "category": "form", "complexity": "medium", "framework": "selenium",
     "description": "Test multi-step form wizard with validation on each step before proceeding"},
    {"id": 47, "category": "form", "complexity": "simple", "framework": "selenium",
     "description": "Test date picker input by selecting a date and verifying the value"},
    {"id": 48, "category": "form", "complexity": "medium", "framework": "playwright",
     "description": "Test autocomplete input field by typing partial text and selecting a suggestion"},
    {"id": 49, "category": "form", "complexity": "simple", "framework": "selenium",
     "description": "Test checkbox and radio button selection and verify form state"},
    {"id": 50, "category": "form", "complexity": "medium", "framework": "selenium",
     "description": "Test textarea character counter updates as user types"},

    # --- IDs 51-60: Table and list interactions ---
    {"id": 51, "category": "table", "complexity": "medium", "framework": "selenium",
     "description": "Test sorting a table by clicking column headers and verifying order"},
    {"id": 52, "category": "table", "complexity": "complex", "framework": "selenium",
     "description": "Test table row inline editing by double-clicking a cell and saving changes"},
    {"id": 53, "category": "table", "complexity": "medium", "framework": "playwright",
     "description": "Test table filtering by entering text in a filter input and verifying rows"},
    {"id": 54, "category": "pagination", "complexity": "medium", "framework": "selenium",
     "description": "Test infinite scroll loading by scrolling to bottom and verifying new items appear"},
    {"id": 55, "category": "search", "complexity": "medium", "framework": "selenium",
     "description": "Test search with filters by applying category filter and verifying results match"},
    {"id": 56, "category": "search", "complexity": "simple", "framework": "playwright",
     "description": "Test search results highlight the matched search term in results"},
    {"id": 57, "category": "table", "complexity": "complex", "framework": "selenium",
     "description": "Test selecting multiple table rows with checkboxes and performing bulk delete"},
    {"id": 58, "category": "pagination", "complexity": "simple", "framework": "selenium",
     "description": "Test that pagination displays correct total count and current page number"},

    # --- IDs 59-68: Dynamic content and modals ---
    {"id": 59, "category": "modal", "complexity": "medium", "framework": "playwright",
     "description": "Test confirmation dialog appears before deleting an item and cancel aborts"},
    {"id": 60, "category": "modal", "complexity": "complex", "framework": "selenium",
     "description": "Test nested modal dialogs by opening a modal from within another modal"},
    {"id": 61, "category": "wait_handling", "complexity": "medium", "framework": "selenium",
     "description": "Test lazy-loaded images appear when scrolling into viewport"},
    {"id": 62, "category": "wait_handling", "complexity": "complex", "framework": "selenium",
     "description": "Test WebSocket notification appears in real-time without page refresh"},
    {"id": 63, "category": "navigation", "complexity": "medium", "framework": "playwright",
     "description": "Test browser back button returns to previous page with correct state"},
    {"id": 64, "category": "navigation", "complexity": "simple", "framework": "selenium",
     "description": "Test breadcrumb navigation links lead to correct parent pages"},
    {"id": 65, "category": "navigation", "complexity": "medium", "framework": "selenium",
     "description": "Test sidebar menu expand and collapse with correct submenu visibility"},
    {"id": 66, "category": "modal", "complexity": "simple", "framework": "selenium",
     "description": "Test tooltip appears on hover over an info icon and disappears on mouseout"},

    # --- IDs 67-76: Error handling and edge cases ---
    {"id": 67, "category": "error_handling", "complexity": "medium", "framework": "selenium",
     "description": "Test 404 page displays when navigating to a non-existent URL"},
    {"id": 68, "category": "error_handling", "complexity": "complex", "framework": "selenium",
     "description": "Test network error handling by simulating offline mode and verifying error message"},
    {"id": 69, "category": "error_handling", "complexity": "medium", "framework": "playwright",
     "description": "Test form submission error displays server error message to user"},
    {"id": 70, "category": "error_handling", "complexity": "complex", "framework": "selenium",
     "description": "Test stale element reference handling when DOM updates during interaction"},
    {"id": 71, "category": "data_driven", "complexity": "medium", "framework": "selenium",
     "description": "Test form validation messages for various invalid email formats using parametrize"},
    {"id": 72, "category": "data_driven", "complexity": "complex", "framework": "selenium",
     "description": "Test cross-browser compatibility by parametrizing browser type for the same test"},
    {"id": 73, "category": "data_driven", "complexity": "medium", "framework": "playwright",
     "description": "Test responsive layout breakpoints with parametrized viewport sizes"},
    {"id": 74, "category": "error_handling", "complexity": "simple", "framework": "selenium",
     "description": "Test that JavaScript console errors are captured after page load"},

    # --- IDs 75-84: Advanced patterns ---
    {"id": 75, "category": "page_object", "complexity": "complex", "framework": "selenium",
     "description": "Test user profile edit using Page Object Model with ProfilePage and SettingsPage"},
    {"id": 76, "category": "page_object", "complexity": "complex", "framework": "playwright",
     "description": "Test search results using Page Object pattern with SearchPage and ResultsPage"},
    {"id": 77, "category": "fixtures", "complexity": "medium", "framework": "selenium",
     "description": "Test using a parametrized fixture that provides different browser configurations"},
    {"id": 78, "category": "fixtures", "complexity": "complex", "framework": "selenium",
     "description": "Test using fixture dependency chain for database setup and browser initialization"},
    {"id": 79, "category": "api_integration", "complexity": "complex", "framework": "selenium",
     "description": "Test API-created data appears in UI table after page refresh"},
    {"id": 80, "category": "api_integration", "complexity": "complex", "framework": "playwright",
     "description": "Test UI form submission triggers correct API call with expected payload"},
    {"id": 81, "category": "workflow", "complexity": "complex", "framework": "selenium",
     "description": "Test user onboarding flow from registration through profile completion wizard"},
    {"id": 82, "category": "workflow", "complexity": "complex", "framework": "playwright",
     "description": "Test file upload, processing progress bar, and download of processed result"},

    # --- IDs 83-92: Accessibility and responsive ---
    {"id": 83, "category": "accessibility", "complexity": "medium", "framework": "selenium",
     "description": "Test ARIA roles are correctly applied to navigation and main content regions"},
    {"id": 84, "category": "accessibility", "complexity": "complex", "framework": "selenium",
     "description": "Test screen reader compatibility by verifying ARIA labels on interactive elements"},
    {"id": 85, "category": "responsive", "complexity": "medium", "framework": "playwright",
     "description": "Test that images resize correctly when viewport width changes"},
    {"id": 86, "category": "responsive", "complexity": "complex", "framework": "selenium",
     "description": "Test touch gesture simulation for swipe navigation on mobile viewport"},
    {"id": 87, "category": "keyboard", "complexity": "medium", "framework": "selenium",
     "description": "Test keyboard shortcuts for copy, paste, and undo in a text editor"},
    {"id": 88, "category": "keyboard", "complexity": "complex", "framework": "playwright",
     "description": "Test focus trap inside a modal dialog using Tab and Shift+Tab"},
    {"id": 89, "category": "accessibility", "complexity": "simple", "framework": "selenium",
     "description": "Test color contrast ratio meets WCAG standards for all text elements"},
    {"id": 90, "category": "responsive", "complexity": "simple", "framework": "selenium",
     "description": "Test that footer sticks to bottom on pages with minimal content"},

    # --- IDs 91-100: Additional scenarios ---
    {"id": 91, "category": "workflow", "complexity": "complex", "framework": "selenium",
     "description": "Test shopping cart quantity update and price recalculation in real-time"},
    {"id": 92, "category": "form", "complexity": "complex", "framework": "selenium",
     "description": "Test rich text editor toolbar buttons for bold italic and link insertion"},
    {"id": 93, "category": "navigation", "complexity": "complex", "framework": "playwright",
     "description": "Test single page application route changes update URL and content correctly"},
    {"id": 94, "category": "assertions", "complexity": "medium", "framework": "selenium",
     "description": "Test that notification badge count updates after marking notifications as read"},
    {"id": 95, "category": "assertions", "complexity": "complex", "framework": "selenium",
     "description": "Test that chart data updates when changing date range filter"},
    {"id": 96, "category": "workflow", "complexity": "medium", "framework": "selenium",
     "description": "Test adding item to favorites list and verifying it appears in favorites page"},
    {"id": 97, "category": "form", "complexity": "medium", "framework": "playwright",
     "description": "Test drag and drop file upload zone accepts files and shows preview"},
    {"id": 98, "category": "authentication", "complexity": "complex", "framework": "selenium",
     "description": "Test concurrent session limit by logging in from two browsers simultaneously"},
    {"id": 99, "category": "search", "complexity": "complex", "framework": "selenium",
     "description": "Test search autocomplete suggestions update as user types each character"},
    {"id": 100, "category": "assertions", "complexity": "simple", "framework": "playwright",
     "description": "Test page load performance by asserting page loads within acceptable time limit"},
]


def get_descriptions_for_count(num_samples: int) -> list[dict]:
    """
    Return exactly num_samples descriptions.
    If num_samples <= len(TEST_DESCRIPTIONS), slice.
    If num_samples > len(TEST_DESCRIPTIONS), cycle with variation suffix.
    """
    if num_samples <= len(TEST_DESCRIPTIONS):
        return TEST_DESCRIPTIONS[:num_samples]

    result = list(TEST_DESCRIPTIONS)
    cycle_num = 1
    while len(result) < num_samples:
        for desc in TEST_DESCRIPTIONS:
            if len(result) >= num_samples:
                break
            varied = desc.copy()
            varied["id"] = len(result) + 1
            varied["description"] = f"{desc['description']} (variation {cycle_num})"
            result.append(varied)
        cycle_num += 1
    return result


def build_generation_prompt(description: str, framework: str = "selenium") -> str:
    """
    Build a structured prompt that instructs LLaMA to generate test code.

    Args:
        description: Natural-language description of what to test.
        framework: 'selenium' or 'playwright'.

    Returns:
        Formatted prompt string.
    """
    framework_details = {
        "selenium": (
            "Use Selenium WebDriver with pytest.\n"
            "Import from: selenium, selenium.webdriver, "
            "selenium.webdriver.common.by, selenium.webdriver.support.ui\n"
            "Use explicit waits (WebDriverWait) instead of time.sleep.\n"
            "Always call driver.quit() in a finally block or fixture teardown."
        ),
        "playwright": (
            "Use Playwright sync API with pytest.\n"
            "Import from: playwright.sync_api\n"
            "Use page.wait_for_selector() or page.wait_for_load_state() for waits.\n"
            "Always close the browser in a finally block or fixture teardown."
        ),
    }

    return f"""You are an expert Python test automation engineer.
Generate a complete pytest test file for the following scenario.

Scenario: {description}

Framework requirements:
{framework_details.get(framework, framework_details['selenium'])}

Code requirements:
- Use pytest framework with proper test function naming (test_ prefix)
- Include ALL necessary imports at the top
- Follow PEP 8 style guidelines
- Add proper assertions that validate actual behavior
- Include a docstring for each test function
- Handle browser setup and teardown properly
- Use a demo/example URL like https://example.com or https://the-internet.herokuapp.com

Output ONLY the Python code. No explanations, no markdown formatting."""


def generate_test_code(description: str, framework: str = "selenium") -> dict:
    """
    Call LLaMA via Ollama to produce test code.

    Args:
        description: What the test should do.
        framework: 'selenium' or 'playwright'.

    Returns:
        dict with keys: raw_response, code, prompt, model, generation_id
    """
    prompt = build_generation_prompt(description, framework)
    generation_id = timestamp_id()

    logger.info("Generating test code for: %s", description[:80])

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        options={
            "temperature": GENERATION_TEMPERATURE,
            "num_predict": GENERATION_MAX_TOKENS,
        },
    )

    raw_response = response["message"]["content"]
    code = extract_code_from_markdown(raw_response)

    logger.info("Generated %d lines of code (id: %s)", code.count("\n") + 1, generation_id)

    return {
        "raw_response": raw_response,
        "code": code,
        "prompt": prompt,
        "model": MODEL_NAME,
        "generation_id": generation_id,
    }


def generate_batch(
    descriptions: list[dict] | None = None,
    framework: str | None = None,
) -> list[dict]:
    """
    Generate test code for multiple descriptions sequentially.

    Args:
        descriptions: List of description dicts from TEST_DESCRIPTIONS.
                      If None, uses TEST_DESCRIPTIONS.
        framework: Override framework for all. If None, uses per-description.

    Returns:
        List of result dicts, each augmented with description metadata.
    """
    if descriptions is None:
        descriptions = TEST_DESCRIPTIONS

    results = []
    total = len(descriptions)

    for i, desc in enumerate(descriptions, start=1):
        fw = framework or desc.get("framework", "selenium")
        logger.info("Generating %d/%d: %s", i, total, desc["description"][:60])

        try:
            result = generate_test_code(desc["description"], fw)
            result["metadata"] = {
                "id": desc["id"],
                "category": desc["category"],
                "complexity": desc["complexity"],
                "framework": fw,
                "description": desc["description"],
            }
            results.append(result)

            # Save individual result as JSON with metadata
            sample_data = {
                "sample_id": result["generation_id"],
                "description_id": desc["id"],
                "category": desc["category"],
                "complexity": desc["complexity"],
                "framework": fw,
                "description": desc["description"],
                "model": result["model"],
                "code": result["code"],
                "code_lines": result["code"].count("\n") + 1,
            }
            save_json(sample_data, GENERATED_DIR / f"test_{desc['id']:03d}_{desc['category']}.json")

        except Exception as e:
            logger.error("Failed to generate test %d: %s", desc["id"], e)
            results.append({
                "metadata": desc,
                "error": str(e),
                "code": "",
            })

    # Save batch summary
    summary = [
        {
            "id": r.get("metadata", {}).get("id"),
            "category": r.get("metadata", {}).get("category"),
            "complexity": r.get("metadata", {}).get("complexity"),
            "generation_id": r.get("generation_id", ""),
            "code_lines": r.get("code", "").count("\n") + 1 if r.get("code") else 0,
            "has_error": "error" in r,
        }
        for r in results
    ]
    save_json(summary, GENERATED_DIR / "batch_summary.json")

    logger.info("Batch complete: %d/%d successful", sum(1 for r in results if "code" in r and r["code"]), total)
    return results


if __name__ == "__main__":
    # Quick test: generate one sample
    result = generate_test_code(
        "Test login with valid credentials on a demo website",
        "selenium",
    )
    print("--- Generated Code ---")
    print(result["code"])
