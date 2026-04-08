from benchmark.datasets import NormalizedSample


def build_prompt(sample: NormalizedSample) -> str:
    if sample.choices:
        choice_lines = "\n".join(f"{key}. {value}" for key, value in sample.choices.items())
        return (
            f"{sample.prompt}\n"
            f"{choice_lines}\n"
            "Reply with only the correct option letter."
        )
    return sample.prompt
