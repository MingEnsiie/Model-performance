# Ollama Benchmark Harness Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local evaluation harness that benchmarks installed Ollama models on mixed Chinese/English general knowledge, reasoning, and coding datasets while recording latency and throughput metrics.

**Architecture:** A Python CLI loads dataset samples, formats prompts, calls the local Ollama HTTP API, scores outputs with task-specific evaluators, and writes JSON/Markdown reports. Dataset adapters stay isolated from runtime metrics collection so sample selection, model execution, and scoring can be tested independently.

**Tech Stack:** Python 3, pytest, requests, datasets, rich

---

## Chunk 1: Project Skeleton

### Task 1: Bootstrap package metadata

**Files:**
- Create: `pyproject.toml`
- Create: `benchmark/__init__.py`
- Create: `README.md`
- Test: `tests/test_smoke.py`

- [ ] **Step 1: Write the failing test**

```python
def test_package_importable():
    import benchmark

    assert benchmark.__all__ == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_smoke.py -v`
Expected: FAIL because the package does not exist yet

- [ ] **Step 3: Write minimal implementation**

Create the package and expose an empty `__all__`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_smoke.py -v`
Expected: PASS

## Chunk 2: Config and Dataset Selection

### Task 2: Encode benchmark suite definitions

**Files:**
- Create: `benchmark/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

```python
from benchmark.config import DEFAULT_SUITE


def test_default_suite_contains_expected_benchmarks():
    assert "mmlu" in DEFAULT_SUITE
    assert "gsm8k" in DEFAULT_SUITE
    assert "humaneval" in DEFAULT_SUITE
    assert "ceval" in DEFAULT_SUITE
    assert "cmmlu" in DEFAULT_SUITE
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL because `benchmark.config` is missing

- [ ] **Step 3: Write minimal implementation**

Add typed benchmark definitions with dataset IDs, split names, language, and scoring mode.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: PASS

## Chunk 3: Ollama Client and Metrics

### Task 3: Measure timing and token throughput

**Files:**
- Create: `benchmark/ollama_client.py`
- Test: `tests/test_ollama_client.py`

- [ ] **Step 1: Write the failing test**

```python
def test_metrics_are_extracted_from_ollama_response():
    payload = {
        "prompt_eval_count": 20,
        "eval_count": 40,
        "total_duration": 5_000_000_000,
        "load_duration": 1_000_000_000,
        "prompt_eval_duration": 2_000_000_000,
        "eval_duration": 2_000_000_000,
    }

    metrics = build_metrics(payload)

    assert metrics.tokens_per_second == 20.0
    assert metrics.ttft_seconds == 3.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ollama_client.py -v`
Expected: FAIL because `build_metrics` does not exist

- [ ] **Step 3: Write minimal implementation**

Implement a small client wrapper that posts to `/api/generate`, returns text plus normalized timing metrics.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ollama_client.py -v`
Expected: PASS

## Chunk 4: Dataset Adapters and Prompt Formatting

### Task 4: Normalize multiple datasets into one task schema

**Files:**
- Create: `benchmark/datasets.py`
- Create: `benchmark/prompts.py`
- Test: `tests/test_datasets.py`

- [ ] **Step 1: Write the failing test**

```python
from benchmark.datasets import normalize_sample


def test_multiple_choice_sample_is_normalized():
    sample = {
        "question": "2 + 2 = ?",
        "A": "3",
        "B": "4",
        "answer": "B",
    }

    normalized = normalize_sample("mmlu", sample)

    assert normalized.choices == {"A": "3", "B": "4"}
    assert normalized.answer == "B"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_datasets.py -v`
Expected: FAIL because dataset normalization is missing

- [ ] **Step 3: Write minimal implementation**

Create a normalized task dataclass plus formatter helpers for multiple-choice, free-form math, and code generation prompts.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_datasets.py -v`
Expected: PASS

## Chunk 5: Scoring

### Task 5: Score benchmark outputs consistently

**Files:**
- Create: `benchmark/scorers.py`
- Test: `tests/test_scorers.py`

- [ ] **Step 1: Write the failing test**

```python
from benchmark.scorers import score_multiple_choice


def test_multiple_choice_scorer_extracts_letter():
    result = score_multiple_choice("The answer is B.", "B")

    assert result.correct is True
    assert result.normalized_prediction == "B"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_scorers.py -v`
Expected: FAIL because the scorer does not exist

- [ ] **Step 3: Write minimal implementation**

Add scorers for multiple choice, numeric final answer extraction, and HumanEval code pass/fail using the canonical evaluator.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_scorers.py -v`
Expected: PASS

## Chunk 6: CLI and Reporting

### Task 6: Produce JSON and Markdown benchmark reports

**Files:**
- Create: `benchmark/cli.py`
- Create: `benchmark/reporting.py`
- Test: `tests/test_reporting.py`

- [ ] **Step 1: Write the failing test**

```python
from benchmark.reporting import summarize_results


def test_summary_contains_accuracy_and_speed():
    report = summarize_results([
        {"benchmark": "mmlu", "correct": True, "tokens_per_second": 10.0},
        {"benchmark": "mmlu", "correct": False, "tokens_per_second": 20.0},
    ])

    assert report["mmlu"]["accuracy"] == 0.5
    assert report["mmlu"]["avg_tokens_per_second"] == 15.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_reporting.py -v`
Expected: FAIL because the reporter does not exist

- [ ] **Step 3: Write minimal implementation**

Implement report aggregation and a CLI command that writes timestamped results under `reports/`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_reporting.py -v`
Expected: PASS

## Chunk 7: Verification Run

### Task 7: Run smoke benchmarks against local models

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Run unit tests**

Run: `pytest -q`
Expected: all tests pass

- [ ] **Step 2: Run smoke benchmark**

Run: `python -m benchmark.cli run --models qwen3.5:9b --benchmarks mmlu gsm8k --limit 3`
Expected: JSON report emitted under `reports/`

- [ ] **Step 3: Run full model inventory benchmark**

Run: `ollama list`
Expected: Installed models enumerated for the final report

- [ ] **Step 4: Document exact commands**

Update `README.md` with setup, smoke test, and full benchmark commands.
