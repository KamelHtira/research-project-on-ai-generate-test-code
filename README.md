# AI-Generated Test Code Quality Research

A research pipeline that automatically **generates**, **validates**, and **corrects** Selenium/Playwright test code using a local LLM (Mistral 7B via Ollama). Built for a Master's thesis on AI test code quality.

---

## How It Works

```
Description  →  LLM generates code  →  Validator detects errors  →  Correctors fix them  →  Results
```

**5 error categories detected:** syntax · import · convention · semantic · style

**2 correction strategies:**
- **Rule-based** — deterministic AST/regex fixes (fast, free)
- **Model-based** — sends errors back to Mistral for AI correction (slower, handles complex cases)

---

## Prerequisites

### 1. Python 3.11+
```bash
pip install -r requirements.txt
```

### 2. Ollama + Mistral 7B
```bash
# Install Ollama from https://ollama.com
ollama pull mistral:7b
ollama serve          # keep this running in the background
```

### 3. Playwright browsers (optional, for running generated tests)
```bash
playwright install chromium
```

---

## Quick Start

> **Note:** `ollama serve` must be running for any command that calls the model.

### Run a single demo (fastest way to see the pipeline)
```bash
python main.py demo
```
Generates one test, validates it, corrects it, and prints before/after error counts.

### Run demo with your own description
```bash
python main.py demo "Test login page with invalid credentials using Selenium"
```

### Validate only (no correction step)
```bash
python main.py validate
```
Generates and validates 5 samples without running any correction. Good for quickly checking error detection.

### Run a batch experiment
```bash
python main.py experiment --num-samples 10
```
Runs the full pipeline on N samples and exports results to `data/results/`.

### Compare strategies side by side
```bash
python main.py compare --num-samples 5
```
Runs rule-based, model-based, and combined iterative correction on the same samples and prints the average error reduction % for each.

---

## Command Reference

| Command | Ollama needed | What it does |
|---|---|---|
| `python main.py validate` | Yes | Generate + validate 5 samples, print errors (no correction) |
| `python main.py demo` | Yes | Full pipeline on 1 sample, print corrected code |
| `python main.py demo "..."` | Yes | Same with a custom description |
| `python main.py experiment --num-samples N` | Yes | Batch run on N samples, save to `data/` |
| `python main.py compare --num-samples N` | Yes | Strategy comparison on N samples |

---

## Running the Test Suite

Unit tests cover the validator, rule-based corrector, model-based corrector, iterative loop, and pipeline.

```bash
# Run all tests
pytest tests/ -v

# Run a specific module
pytest tests/test_validator.py -v
pytest tests/test_rule_based.py -v
pytest tests/test_model_based.py -v
pytest tests/test_iterative.py -v
pytest tests/test_pipeline.py -v

# Run with short output
pytest tests/ -q
```

> **Note:** `test_model_based.py` and `test_pipeline.py` require Ollama to be running.

---

## Project Structure

```
thesis/
├── main.py                  # CLI entry point
├── pipeline.py              # Orchestrates generate → validate → correct
├── generator.py             # LLM test code generation (100 descriptions)
├── validator.py             # 5-category error detection
├── evaluator.py             # Metrics and result export
├── config.py                # All parameters (model, thresholds, paths)
├── utils.py                 # Shared helpers
├── correctors/
│   ├── rule_based.py        # Deterministic AST/regex fixes
│   ├── model_based.py       # LLM-powered correction
│   └── iterative.py         # Feedback loop combining both strategies
├── tests/                   # pytest unit tests
├── data/
│   ├── generated/           # Raw LLM output (.json)
│   ├── validated/           # Validation results (.json)
│   ├── corrected/           # Corrected code (.json)
│   └── results/             # Experiment metrics (.csv / .json)
├── figures/                 # Generated charts
├── notebooks/
│   └── analysis.ipynb       # Jupyter notebook for result analysis
└── requirements.txt
```

---

## Configuration

All parameters are in `config.py`:

| Parameter | Default | Description |
|---|---|---|
| `MODEL_NAME` | `mistral:7b` | Ollama model used for generation and correction |
| `GENERATION_TEMPERATURE` | `0.7` | Creativity for code generation |
| `CORRECTION_TEMPERATURE` | `0.3` | Precision for correction (lower = more deterministic) |
| `MAX_ITERATIONS` | `5` | Max correction loop iterations |
| `EARLY_STOP_ON_CLEAN` | `True` | Stop early when 0 errors remain |

---

## Results & Analysis

After running an experiment, results are saved to `data/results/`:
- `results.csv` — per-sample metrics (errors before/after, iterations, strategies used)
- `results.json` — full structured output

Open `notebooks/analysis.ipynb` to reproduce all thesis figures.
