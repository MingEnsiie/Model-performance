import argparse
import json

import requests

from benchmark.ollama_client import OllamaClient
from benchmark.runner import run_suite, write_report


def list_models(base_url: str) -> list[str]:
    response = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=30)
    response.raise_for_status()
    payload = response.json()
    return [item["name"] for item in payload.get("models", [])]


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark local Ollama models")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=int, default=600)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--models", nargs="*", default=None)
    run_parser.add_argument("--benchmarks", nargs="+", required=True)
    run_parser.add_argument("--limit", type=int, default=3)

    args = parser.parse_args()
    if args.command == "run":
        models = args.models or list_models(args.base_url)
        client = OllamaClient(base_url=args.base_url, timeout=args.timeout)
        report = run_suite(
            models=models,
            benchmarks=args.benchmarks,
            limit=args.limit,
            base_url=args.base_url,
            client=client,
            output_dir="reports",
        )
        path = write_report(report)
        print(json.dumps({"report_path": str(path), "models": models}, ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
