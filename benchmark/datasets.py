from dataclasses import dataclass, field


@dataclass(frozen=True)
class NormalizedSample:
    benchmark: str
    prompt: str
    answer: str
    choices: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)


def normalize_sample(benchmark: str, sample: dict) -> NormalizedSample:
    choices = {key: sample[key] for key in ("A", "B", "C", "D") if key in sample}
    prompt = sample.get("question") or sample.get("prompt") or sample.get("task_id", "")
    answer = str(sample.get("answer") or sample.get("target") or sample.get("canonical_solution") or "")
    metadata = {}
    for key in ("test", "entry_point", "task_id", "tools", "sample_id"):
        if key in sample:
            metadata[key] = sample[key]
    return NormalizedSample(benchmark=benchmark, prompt=prompt, answer=answer, choices=choices, metadata=metadata)
