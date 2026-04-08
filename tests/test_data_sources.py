import csv
import io
import zipfile
from pathlib import Path

import pandas as pd

from benchmark.data_sources import _load_ceval, _load_ceval_parquet_dir, _load_cmmlu


def test_load_cmmlu_reads_top_level_dev_and_test_dirs(tmp_path: Path):
    archive_path = tmp_path / "cmmlu.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=["Question", "A", "B", "C", "D", "Answer"])
        writer.writeheader()
        writer.writerow(
            {"Question": "2+2?", "A": "3", "B": "4", "C": "5", "D": "6", "Answer": "B"}
        )
        archive.writestr("dev/math.csv", buffer.getvalue())

    samples = _load_cmmlu(archive_path, limit=1)

    assert len(samples) == 1
    assert samples[0].answer == "B"


def test_load_ceval_reads_top_level_val_dir(tmp_path: Path):
    archive_path = tmp_path / "ceval.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=["question", "A", "B", "C", "D", "answer"])
        writer.writeheader()
        writer.writerow(
            {"question": "首都?", "A": "上海", "B": "北京", "C": "广州", "D": "深圳", "answer": "B"}
        )
        archive.writestr("val/history_val.csv", buffer.getvalue())

    samples = _load_ceval(archive_path, limit=1)

    assert len(samples) == 1
    assert samples[0].answer == "B"


def test_load_ceval_parquet_dir_reads_subject_files(tmp_path: Path):
    dataset_dir = tmp_path / "ceval"
    subject_dir = dataset_dir / "clinical_medicine"
    subject_dir.mkdir(parents=True)
    frame = pd.DataFrame(
        [
            {
                "question": "首都?",
                "A": "上海",
                "B": "北京",
                "C": "广州",
                "D": "深圳",
                "answer": "B",
            }
        ]
    )
    frame.to_parquet(subject_dir / "val-00000-of-00001.parquet")

    samples = _load_ceval_parquet_dir(dataset_dir, limit=1)

    assert len(samples) == 1
    assert samples[0].answer == "B"
