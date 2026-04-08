from benchmark.scorers import score_multiple_choice
from benchmark.runner import score_humaneval
from benchmark.datasets import NormalizedSample


def test_multiple_choice_scorer_extracts_letter():
    result = score_multiple_choice("The answer is B.", "B")

    assert result.correct is True
    assert result.normalized_prediction == "B"


def test_multiple_choice_scorer_prefers_final_answer_letter():
    prediction = "Reasoning mentions A and C, but the final answer is B"

    result = score_multiple_choice(prediction, "B")

    assert result.correct is True
    assert result.normalized_prediction == "B"


def test_humaneval_scoring_executes_check():
    sample = NormalizedSample(
        benchmark="humaneval",
        prompt="def add(a, b):\n",
        answer="",
        metadata={
            "test": "def check(fn):\n    assert fn(1, 2) == 3",
            "entry_point": "add",
        },
    )

    correct, _ = score_humaneval(sample, "    return a + b")

    assert correct is True


def test_humaneval_scoring_ignores_markdown_wrapper():
    sample = NormalizedSample(
        benchmark="humaneval",
        prompt="def add(a, b):\n",
        answer="",
        metadata={
            "test": "def check(fn):\n    assert fn(1, 2) == 3",
            "entry_point": "add",
        },
    )

    prediction = (
        "```python\n"
        "    return a + b\n"
        "```\n\n"
        "This uses direct addition.\n"
    )

    correct, _ = score_humaneval(sample, prediction)

    assert correct is True
