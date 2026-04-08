"""
逐模型顺序评测 ceval 全量（120题），结果增量写入 reports/full_eval.json
"""
import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime

MODELS = [
    "nemotron-cascade-2:30b",
    "qwen3.5:122b-a10b",
    "qwen3.5:35b-a3b-bf16",
    "nemotron-3-nano:latest",
    "qwen3.5:35b",
    "qwen3.5:9b",
]
BENCHMARKS = ["humaneval"]
FULL_EVAL_PATH = Path("reports/humaneval_full.json")

# 加载已有进度（支持断点续跑）
if FULL_EVAL_PATH.exists():
    existing = json.loads(FULL_EVAL_PATH.read_text())
    all_rows: list[dict] = existing.get("rows", [])
    all_summary: dict = existing.get("summary", {})
    done_models = set(all_summary.keys())
else:
    all_rows = []
    all_summary = {}
    done_models = set()

print(f"[{datetime.now():%H:%M:%S}] Already done: {done_models or 'none'}", flush=True)

for model in MODELS:
    if model in done_models:
        print(f"[{datetime.now():%H:%M:%S}] SKIP {model} (already in results)", flush=True)
        continue

    timeout = 300

    print(f"[{datetime.now():%H:%M:%S}] START {model} (timeout={timeout})", flush=True)
    sys.stdout.flush()

    cmd = [
        ".venv/bin/python", "-m", "benchmark.cli",
        "--timeout", str(timeout),
        "run",
        "--models", model,
        "--limit", "164",
        "--benchmarks", *BENCHMARKS,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"  ERROR: {result.stderr[:500]}", flush=True)
        continue

    report = json.loads(Path("reports/latest_report.json").read_text())
    all_rows.extend(report.get("rows", []))
    all_summary.update(report.get("summary", {}))

    FULL_EVAL_PATH.write_text(
        json.dumps({"summary": all_summary, "rows": all_rows}, ensure_ascii=False, indent=2)
    )
    s = report["summary"].get(model, {})
    print(
        f"[{datetime.now():%H:%M:%S}] DONE  {model}  "
        f"acc={s.get('accuracy', 0):.2f}  "
        f"tps={s.get('avg_tokens_per_second', 0):.1f}  "
        f"errors={s.get('errors', 0)}",
        flush=True,
    )

print(f"[{datetime.now():%H:%M:%S}] All models complete.", flush=True)
