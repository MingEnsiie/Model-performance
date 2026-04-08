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
