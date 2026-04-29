"""
Central configuration for the thesis pipeline.
All tunable parameters live here so experiments are reproducible.
"""
from pathlib import Path

# --- Paths ---
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
GENERATED_DIR = DATA_DIR / "generated"
VALIDATED_DIR = DATA_DIR / "validated"
CORRECTED_DIR = DATA_DIR / "corrected"
RESULTS_DIR = DATA_DIR / "results"
LOG_DIR = BASE_DIR / "logs"

# --- LLaMA / Ollama ---
MODEL_NAME = "mistral:7b"
OLLAMA_HOST = "http://localhost:11434"
GENERATION_TEMPERATURE = 0.7
GENERATION_MAX_TOKENS = 2048
CORRECTION_TEMPERATURE = 0.3
CORRECTION_MAX_TOKENS = 2048

# --- Validation thresholds ---
ERROR_CATEGORIES = ["syntax", "import", "convention", "semantic", "style"]
SEVERITY_WEIGHTS = {
    "syntax": 1.0,
    "import": 0.9,
    "convention": 0.5,
    "semantic": 0.8,
    "style": 0.2,
}

# --- Correction ---
MAX_ITERATIONS = 5
EARLY_STOP_ON_CLEAN = True

# --- Evaluation ---
EXPORT_FORMAT = "both"  # "csv", "json", or "both"

# --- Logging ---
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
