from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _expected_models_from_ollama_list_snapshot() -> list[str]:
    lines = (ROOT / "tests" / "fixtures" / "ollama_list.txt").read_text().splitlines()
    models = []
    for line in lines[1:]:
        stripped = line.strip()
        if not stripped:
            continue
        models.append(stripped.split()[0])
    return models


def _documented_models() -> list[str]:
    lines = (ROOT / "MODEL_OVERVIEW.md").read_text().splitlines()
    in_table = False
    models = []
    for line in lines:
        if line == "## Model Structure":
            in_table = True
            continue
        if in_table and line.startswith("## "):
            break
        if not in_table or not line.startswith("| `"):
            continue
        models.append(line.split("|")[1].strip().strip("`"))
    return models


def test_model_overview_matches_ollama_list_snapshot():
    assert _documented_models() == _expected_models_from_ollama_list_snapshot()
