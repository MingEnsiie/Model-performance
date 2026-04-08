# Ollama Benchmark Harness

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Smoke run

```bash
.venv/bin/python -m benchmark.cli run --models qwen3.5:9b --benchmarks mmlu gsm8k ceval cmmlu --limit 1
```

## Full local inventory

```bash
.venv/bin/python -m benchmark.cli run --benchmarks mmlu gsm8k humaneval ceval cmmlu --limit 5
```
