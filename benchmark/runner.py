import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from benchmark.data_sources import load_samples
from benchmark.datasets import NormalizedSample
from benchmark.ollama_client import OllamaClient
from benchmark.prompts import build_prompt
from benchmark.reporting import summarize_results
from benchmark.scorers import score_bfcl, score_multiple_choice


@dataclass
class BenchmarkRow:
    model: str
    benchmark: str
    prompt: str
    prediction: str
    correct: bool
    tokens_per_second: float
    ttft_seconds: float
    total_seconds: float


def extract_gsm8k_answer(text: str) -> str:
    marker = re.search(r"####\s*(-?[0-9][0-9,]*(?:\.[0-9]+)?)", text)
    if marker:
        return marker.group(1).replace(",", "")
    matches = re.findall(r"-?[0-9][0-9,]*(?:\.[0-9]+)?", text)
    return matches[-1].replace(",", "") if matches else text.strip()


def extract_humaneval_code(prediction: str) -> str:
    fenced = re.search(r"```(?:python)?\n(.*?)```", prediction, re.DOTALL)
    if fenced:
        return fenced.group(1).strip("\n")
    return prediction


def score_humaneval(sample: NormalizedSample, prediction: str) -> tuple[bool, str]:
    namespace: dict[str, object] = {}
    code_body = extract_humaneval_code(prediction)
    code = f"{sample.prompt}{code_body}\n{sample.metadata.get('test', '')}\ncheck({sample.metadata.get('entry_point', '')})"
    try:
        exec(code, namespace, namespace)
    except Exception:
        return False, prediction
    return True, prediction


def _bfcl_tools_to_ollama(functions: list[dict]) -> list[dict]:
    """Convert BFCL function defs (type=dict) to Ollama tool schema (type=object)."""
    def fix_type(obj: object) -> object:
        if isinstance(obj, dict):
            return {k: ("object" if k == "type" and v == "dict" else fix_type(v)) for k, v in obj.items()}
        if isinstance(obj, list):
            return [fix_type(i) for i in obj]
        return obj

    tools = []
    for fn in functions:
        tools.append({"type": "function", "function": fix_type(fn)})
    return tools  # type: ignore[return-value]


def score_sample(sample: NormalizedSample, prediction: str) -> tuple[bool, str]:
    benchmark = sample.benchmark
    answer = sample.answer
    if benchmark in {"mmlu", "ceval", "cmmlu"}:
        result = score_multiple_choice(prediction, answer)
        return result.correct, result.normalized_prediction
    if benchmark == "gsm8k":
        normalized_prediction = extract_gsm8k_answer(prediction)
        normalized_answer = extract_gsm8k_answer(answer)
        return normalized_prediction == normalized_answer, normalized_prediction
    if benchmark == "humaneval":
        return score_humaneval(sample, prediction)
    return False, prediction


def _run_bfcl_sample(client: OllamaClient, model: str, sample: NormalizedSample) -> dict:
    import json as _json
    tools_raw = _json.loads(sample.metadata.get("tools", "[]"))
    tools = _bfcl_tools_to_ollama(tools_raw)
    messages = [{"role": "user", "content": sample.prompt}]
    result = client.chat_with_tools(model=model, messages=messages, tools=tools, options={"temperature": 0})
    score = score_bfcl(result["tool_calls"], sample.answer)
    row = BenchmarkRow(
        model=model,
        benchmark=sample.benchmark,
        prompt=sample.prompt,
        prediction=score.normalized_prediction,
        correct=score.correct,
        tokens_per_second=result["metrics"].tokens_per_second,
        ttft_seconds=result["metrics"].ttft_seconds,
        total_seconds=result["metrics"].total_seconds,
    )
    row_dict = asdict(row)
    row_dict["error"] = ""
    return row_dict


def run_suite(
    models: list[str],
    benchmarks: list[str],
    limit: int,
    base_url: str,
    client: OllamaClient | None = None,
    output_dir: Path | str | None = None,
) -> dict:
    client = client or OllamaClient(base_url=base_url)
    rows: list[dict] = []
    for benchmark in benchmarks:
        samples = load_samples(benchmark, limit=limit)
        for sample in samples:
            for model in models:
                try:
                    if benchmark.startswith("bfcl_"):
                        row_dict = _run_bfcl_sample(client, model, sample)
                    else:
                        prompt = build_prompt(sample)
                        result = client.generate(model=model, prompt=prompt, options={"temperature": 0})
                        correct, _ = score_sample(sample, result["text"])
                        row = BenchmarkRow(
                            model=model,
                            benchmark=sample.benchmark,
                            prompt=sample.prompt,
                            prediction=result["text"],
                            correct=correct,
                            tokens_per_second=result["metrics"].tokens_per_second,
                            ttft_seconds=result["metrics"].ttft_seconds,
                            total_seconds=result["metrics"].total_seconds,
                        )
                        row_dict = asdict(row)
                        row_dict["error"] = ""
                    rows.append(row_dict)
                except Exception as exc:
                    rows.append(
                        {
                            "model": model,
                            "benchmark": sample.benchmark,
                            "prompt": sample.prompt,
                            "prediction": "",
                            "correct": False,
                            "tokens_per_second": 0.0,
                            "ttft_seconds": 0.0,
                            "total_seconds": 0.0,
                            "error": str(exc),
                        }
                    )
                if output_dir is not None:
                    write_report({"summary": summarize_by_model(rows), "rows": rows}, output_dir=output_dir)
    return {"summary": summarize_by_model(rows), "rows": rows}


def summarize_by_model(rows: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["model"], []).append(row)
    summary = {}
    for model, model_rows in grouped.items():
        accuracy = sum(1 for row in model_rows if row["correct"]) / len(model_rows)
        speed = sum(row["tokens_per_second"] for row in model_rows) / len(model_rows)
        ttft = sum(row["ttft_seconds"] for row in model_rows) / len(model_rows)
        grouped_benchmarks = summarize_results(model_rows)
        summary[model] = {
            "accuracy": accuracy,
            "avg_tokens_per_second": speed,
            "avg_ttft_seconds": ttft,
            "errors": sum(1 for row in model_rows if row.get("error")),
            "benchmarks": grouped_benchmarks,
        }
    return summary


def write_report(report: dict, output_dir: Path | str = "reports") -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    target = output_path / "latest_report.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return target
