from benchmark import cli


def test_cli_passes_timeout_to_client(monkeypatch):
    captured = {}

    class _Client:
        def __init__(self, base_url, timeout):
            captured["base_url"] = base_url
            captured["timeout"] = timeout

    monkeypatch.setattr("benchmark.cli.OllamaClient", _Client)
    monkeypatch.setattr("benchmark.cli.run_suite", lambda **kwargs: {"summary": {}, "rows": []})
    monkeypatch.setattr("benchmark.cli.write_report", lambda report: "reports/latest_report.json")

    monkeypatch.setattr(
        "sys.argv",
        [
            "benchmark.cli",
            "--base-url",
            "http://127.0.0.1:11434",
            "--timeout",
            "42",
            "run",
            "--models",
            "qwen3.5:9b",
            "--benchmarks",
            "ceval",
        ],
    )

    cli.main()

    assert captured == {"base_url": "http://127.0.0.1:11434", "timeout": 42}
