"""
Shared utility functions: file I/O, code extraction, logging, timestamps.
"""
import re
import logging
import json
from pathlib import Path
from datetime import datetime

from config import LOG_LEVEL, LOG_FORMAT, LOG_DIR


def setup_logger(name: str) -> logging.Logger:
    """
    Create a named logger that writes to both console and a log file.

    Args:
        name: Logger name (typically __name__ of the calling module).

    Returns:
        Configured logging.Logger.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))

    formatter = logging.Formatter(LOG_FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    ensure_dir(LOG_DIR)
    file_handler = logging.FileHandler(LOG_DIR / "pipeline.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def extract_code_from_markdown(text: str) -> str:
    """
    Extract Python code from a markdown-formatted LLM response.

    Handles ```python ... ```, ``` ... ```, or raw code.
    """
    match = re.search(r"```python\s*\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()

    match = re.search(r"```\s*\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()

    return text.strip()


def save_code(code: str, directory: Path, filename: str) -> Path:
    """
    Write code string to a .py file in the given directory.

    Returns:
        Path to the saved file.
    """
    ensure_dir(directory)
    filepath = directory / filename
    filepath.write_text(code, encoding="utf-8")
    return filepath


def load_code(filepath: Path) -> str:
    """Read a .py file and return its contents as a string."""
    return Path(filepath).read_text(encoding="utf-8")


def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if it doesn't exist. Return the path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def timestamp_id() -> str:
    """Generate a timestamp-based ID: '20240115_143022'."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_json(data, filepath: Path) -> Path:
    """Save data as formatted JSON. Returns the path."""
    filepath = Path(filepath)
    ensure_dir(filepath.parent)
    filepath.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return filepath


def load_json(filepath: Path):
    """Load and return JSON data from file."""
    return json.loads(Path(filepath).read_text(encoding="utf-8"))
