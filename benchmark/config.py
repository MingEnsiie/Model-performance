from dataclasses import dataclass


@dataclass(frozen=True)
class BenchmarkDef:
    name: str
    source: str
    language: str
    task_type: str


DEFAULT_SUITE = {
    "mmlu": BenchmarkDef("mmlu", "hendrycks/test", "en", "multiple_choice"),
    "gsm8k": BenchmarkDef("gsm8k", "openai/grade-school-math", "en", "math"),
    "humaneval": BenchmarkDef("humaneval", "openai/human-eval", "en", "code"),
    "ceval": BenchmarkDef("ceval", "ceval/official", "zh", "multiple_choice"),
    "cmmlu": BenchmarkDef("cmmlu", "cmmlu/official", "zh", "multiple_choice"),
    "mgsm_zh": BenchmarkDef("mgsm_zh", "google-research/url-nlp", "zh", "math"),
}
