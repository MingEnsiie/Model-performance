from benchmark.datasets import NormalizedSample
from pathlib import Path

from benchmark.runner import run_suite


class _FakeMetrics:
    tokens_per_second = 10.0
    ttft_seconds = 1.0
    total_seconds = 2.0


class _FailingClient:
    def __init__(self):
        self.calls = 0

    def generate(self, model: str, prompt: str, options: dict | None = None):
        self.calls += 1
        if model == "bad-model":
            raise RuntimeError("500 Server Error")
        return {"text": "18", "metrics": _FakeMetrics()}


def test_run_suite_records_error_and_continues(monkeypatch):
    monkeypatch.setattr(
        "benchmark.runner.load_samples",
        lambda benchmark, limit=None: [
            NormalizedSample(benchmark=benchmark, prompt="What is 9+9?", answer="18")
        ],
    )

    report = run_suite(
        models=["bad-model", "good-model"],
        benchmarks=["gsm8k"],
        limit=1,
        base_url="http://127.0.0.1:11434",
        client=_FailingClient(),
    )

    assert len(report["rows"]) == 2
    assert report["rows"][0]["error"] == "500 Server Error"
    assert report["rows"][1]["correct"] is True


def test_run_suite_writes_progress_after_each_model(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(
        "benchmark.runner.load_samples",
        lambda benchmark, limit=None: [
            NormalizedSample(benchmark=benchmark, prompt="What is 9+9?", answer="18")
        ],
    )

    progress_paths = []

    def fake_write(report, output_dir="reports"):
        path = Path(output_dir) / f"snapshot_{len(progress_paths)}.json"
        progress_paths.append(path)
        return path

    monkeypatch.setattr("benchmark.runner.write_report", fake_write)

    run_suite(
        models=["model-a", "model-b"],
        benchmarks=["gsm8k"],
        limit=1,
        base_url="http://127.0.0.1:11434",
        client=_FailingClient(),
        output_dir=tmp_path,
    )

    assert len(progress_paths) == 2
