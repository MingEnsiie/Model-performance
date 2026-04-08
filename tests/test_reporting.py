from benchmark.reporting import summarize_results


def test_summary_contains_accuracy_and_speed():
    report = summarize_results(
        [
            {"benchmark": "mmlu", "correct": True, "tokens_per_second": 10.0},
            {"benchmark": "mmlu", "correct": False, "tokens_per_second": 20.0},
        ]
    )

    assert report["mmlu"]["accuracy"] == 0.5
    assert report["mmlu"]["avg_tokens_per_second"] == 15.0
