from benchmark.config import DEFAULT_SUITE


def test_default_suite_contains_expected_benchmarks():
    assert "mmlu" in DEFAULT_SUITE
    assert "gsm8k" in DEFAULT_SUITE
    assert "humaneval" in DEFAULT_SUITE
    assert "ceval" in DEFAULT_SUITE
    assert "cmmlu" in DEFAULT_SUITE
