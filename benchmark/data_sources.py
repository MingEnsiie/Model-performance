import csv
import gzip
import io
import json
import tarfile
import zipfile
from pathlib import Path

import pandas as pd
import requests

from benchmark.datasets import NormalizedSample, normalize_sample


_HF_BFCL = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"

DATASETS = {
    "mmlu": {
        "url": "https://people.eecs.berkeley.edu/~hendrycks/data.tar",
        "kind": "tar",
    },
    "gsm8k": {
        "url": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
        "kind": "raw",
    },
    "humaneval": {
        "url": "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz",
        "kind": "raw",
    },
    "ceval": {
        "kind": "ceval_parquet",
        "subjects": [
            "clinical_medicine",
            "computer_network",
            "college_programming",
            "high_school_mathematics",
            "law",
        ],
    },
    "cmmlu": {
        "url": "https://github.com/haonan-li/CMMLU/archive/refs/heads/master.zip",
        "kind": "zip",
    },
    "bfcl_simple": {
        "url": f"{_HF_BFCL}/BFCL_v3_simple.json",
        "answer_url": f"{_HF_BFCL}/possible_answer/BFCL_v3_simple.json",
        "kind": "bfcl",
    },
    "bfcl_multiple": {
        "url": f"{_HF_BFCL}/BFCL_v3_multiple.json",
        "answer_url": f"{_HF_BFCL}/possible_answer/BFCL_v3_multiple.json",
        "kind": "bfcl",
    },
    "bfcl_parallel": {
        "url": f"{_HF_BFCL}/BFCL_v3_parallel.json",
        "answer_url": f"{_HF_BFCL}/possible_answer/BFCL_v3_parallel.json",
        "kind": "bfcl",
    },
}


class DatasetCache:
    def __init__(self, root: Path | str = "data_cache") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def get_path(self, name: str) -> Path:
        kind = DATASETS[name]["kind"]
        if kind == "tar":
            suffix = ".tar"
        elif kind == "raw":
            suffix = ".data"
        elif kind == "ceval_parquet":
            suffix = ""
        elif kind == "bfcl":
            suffix = ""  # directory
        else:
            suffix = ".zip"
        return self.root / f"{name}{suffix}"

    def ensure(self, name: str) -> Path:
        target = self.get_path(name)
        if target.exists():
            return target
        kind = DATASETS[name]["kind"]
        if kind == "ceval_parquet":
            target.mkdir(parents=True, exist_ok=True)
            for subject in DATASETS[name]["subjects"]:
                subject_dir = target / subject
                subject_dir.mkdir(parents=True, exist_ok=True)
                response = requests.get(
                    f"https://huggingface.co/datasets/ceval/ceval-exam/resolve/main/{subject}/val-00000-of-00001.parquet",
                    timeout=600,
                )
                response.raise_for_status()
                (subject_dir / "val-00000-of-00001.parquet").write_bytes(response.content)
            return target
        if kind == "bfcl":
            target.mkdir(parents=True, exist_ok=True)
            for key, filename in [("url", "questions.json"), ("answer_url", "answers.json")]:
                url = DATASETS[name][key]
                response = requests.get(url, timeout=600)
                response.raise_for_status()
                (target / filename).write_bytes(response.content)
            return target
        url = DATASETS[name]["url"]
        response = requests.get(url, timeout=600)
        response.raise_for_status()
        target.write_bytes(response.content)
        return target


def _iter_zip_rows(path: Path, suffix: str):
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if name.endswith(suffix):
                yield name, archive.read(name)


def _iter_tar_rows(path: Path, suffix: str):
    with tarfile.open(path) as archive:
        for member in archive.getmembers():
            if member.isfile() and member.name.endswith(suffix):
                extracted = archive.extractfile(member)
                if extracted is not None:
                    yield member.name, extracted.read()


def load_samples(name: str, limit: int | None = None, cache: DatasetCache | None = None) -> list[NormalizedSample]:
    cache = cache or DatasetCache()
    path = cache.ensure(name)
    if name == "mmlu":
        return _load_mmlu(path, limit)
    if name == "gsm8k":
        return _load_gsm8k(path, limit)
    if name == "humaneval":
        return _load_humaneval(path, limit)
    if name == "ceval":
        return _load_ceval(path, limit)
    if name == "cmmlu":
        return _load_cmmlu(path, limit)
    if name.startswith("bfcl_"):
        return _load_bfcl(name, path, limit)
    raise KeyError(name)


def _load_mmlu(path: Path, limit: int | None) -> list[NormalizedSample]:
    samples = []
    for _, raw in _iter_tar_rows(path, "_test.csv"):
        text = raw.decode("utf-8")
        reader = csv.reader(io.StringIO(text))
        for row in reader:
            if len(row) >= 6:
                sample = {"question": row[0], "A": row[1], "B": row[2], "C": row[3], "D": row[4], "answer": row[5]}
                samples.append(normalize_sample("mmlu", sample))
                if limit and len(samples) >= limit:
                    return samples
    return samples


def _load_gsm8k(path: Path, limit: int | None) -> list[NormalizedSample]:
    samples = []
    raw = path.read_text(encoding="utf-8")
    for line in raw.splitlines():
        sample = json.loads(line)
        samples.append(normalize_sample("gsm8k", sample))
        if limit and len(samples) >= limit:
            break
    return samples


def _load_humaneval(path: Path, limit: int | None) -> list[NormalizedSample]:
    samples = []
    with gzip.GzipFile(fileobj=io.BytesIO(path.read_bytes())) as zipped:
        for line in zipped.read().decode("utf-8").splitlines():
            sample = json.loads(line)
            samples.append(normalize_sample("humaneval", sample))
            if limit and len(samples) >= limit:
                break
    return samples


def _load_ceval(path: Path, limit: int | None) -> list[NormalizedSample]:
    if path.is_dir():
        return _load_ceval_parquet_dir(path, limit)
    samples = []
    for name, raw in _iter_zip_rows(path, "_val.csv"):
        if "val/" not in name:
            continue
        text = raw.decode("utf-8")
        reader = csv.DictReader(io.StringIO(text))
        for row in reader:
            samples.append(normalize_sample("ceval", row))
            if limit and len(samples) >= limit:
                return samples
    return samples


def _load_ceval_parquet_dir(path: Path, limit: int | None) -> list[NormalizedSample]:
    samples = []
    for parquet_path in sorted(path.glob("*/val-00000-of-00001.parquet")):
        frame = pd.read_parquet(parquet_path)
        for row in frame.to_dict(orient="records"):
            samples.append(normalize_sample("ceval", row))
            if limit and len(samples) >= limit:
                return samples
    return samples


def _load_cmmlu(path: Path, limit: int | None) -> list[NormalizedSample]:
    samples = []
    for name, raw in _iter_zip_rows(path, ".csv"):
        if "test/" not in name and "dev/" not in name:
            continue
        text = raw.decode("utf-8")
        reader = csv.DictReader(io.StringIO(text))
        for row in reader:
            normalized = normalize_sample(
                "cmmlu",
                {
                    "question": row.get("Question", ""),
                    "A": row.get("A", ""),
                    "B": row.get("B", ""),
                    "C": row.get("C", ""),
                    "D": row.get("D", ""),
                    "answer": row.get("Answer", ""),
                },
            )
            samples.append(normalized)
            if limit and len(samples) >= limit:
                return samples
    return samples


def _load_bfcl(name: str, path: Path, limit: int | None) -> list[NormalizedSample]:
    questions_path = path / "questions.json"
    answers_path = path / "answers.json"

    # Build id → ground_truth map from answers file
    answers: dict[str, list] = {}
    for line in answers_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        answers[obj["id"]] = obj.get("ground_truth", [])

    samples = []
    for line in questions_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        sample_id = obj["id"]
        # question is [[{role, content}, ...], ...]  — take first turn's first message
        turns = obj.get("question", [[]])
        user_content = turns[0][0]["content"] if turns and turns[0] else ""
        tools = obj.get("function", [])
        ground_truth = answers.get(sample_id, [])
        samples.append(
            normalize_sample(
                name,
                {
                    "question": user_content,
                    "answer": json.dumps(ground_truth),
                    "tools": json.dumps(tools),
                    "sample_id": sample_id,
                },
            )
        )
        if limit and len(samples) >= limit:
            break
    return samples
