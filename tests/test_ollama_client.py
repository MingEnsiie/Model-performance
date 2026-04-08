from benchmark.ollama_client import OllamaClient, build_metrics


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


def test_client_uses_configured_timeout(monkeypatch):
    captured = {}

    class _Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"response": "ok"}

    def fake_post(url, json, timeout):
        captured["timeout"] = timeout
        return _Response()

    monkeypatch.setattr("benchmark.ollama_client.requests.post", fake_post)

    client = OllamaClient(timeout=12)
    client.generate("model", "prompt")

    assert captured["timeout"] == 12
