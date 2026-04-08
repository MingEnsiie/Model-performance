import json
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ScoreResult:
    correct: bool
    normalized_prediction: str


def score_multiple_choice(prediction: str, answer: str) -> ScoreResult:
    matches = re.findall(r"\b([A-D])\b", prediction.upper())
    normalized = matches[-1] if matches else prediction.strip().upper()
    return ScoreResult(correct=normalized == answer.upper(), normalized_prediction=normalized)


# ---------------------------------------------------------------------------
# BFCL scorer
#
# Ground truth format (from possible_answer/ files):
#   [{"func_name": {"param": [acceptable_val, ...], ...}}, ...]
#
# Each outer list item = one required tool call.
# Each param maps to a list of acceptable values; "" means the param is optional
# (model may omit it or pass any value).
# ---------------------------------------------------------------------------

def _normalize_value(v: object) -> object:
    """Coerce strings that look like numbers/booleans to their Python equivalents."""
    if isinstance(v, str):
        low = v.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        try:
            return int(v)
        except ValueError:
            pass
        try:
            return float(v)
        except ValueError:
            pass
    return v


def _value_acceptable(pred_val: object, acceptable: list) -> bool:
    """Return True if pred_val matches any entry in the acceptable list."""
    norm_pred = _normalize_value(pred_val)
    for av in acceptable:
        if av == "":
            # empty string = optional / any value accepted
            return True
        if _normalize_value(av) == norm_pred:
            return True
    return False


def _call_matches_gt(pred_name: str, pred_args: dict, gt_entry: dict) -> bool:
    """
    gt_entry is like {"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}
    """
    if len(gt_entry) != 1:
        return False
    gt_name, gt_params = next(iter(gt_entry.items()))

    # Function name comparison: support dotted names (math.factorial → factorial)
    def _short(name: str) -> str:
        return name.split(".")[-1].lower()

    if _short(pred_name) != _short(gt_name):
        return False

    for param, acceptable in gt_params.items():
        if param not in pred_args:
            # param absent — acceptable only if "" is in the acceptable list
            if "" not in acceptable:
                return False
        else:
            if not _value_acceptable(pred_args[param], acceptable):
                return False
    return True


def score_bfcl(tool_calls: list[dict], ground_truth_json: str) -> ScoreResult:
    """
    tool_calls : Ollama tool_calls list
        [{"function": {"name": "...", "arguments": {...}}}, ...]
    ground_truth_json : JSON string from BFCL answer file
        [{"func_name": {"param": [v1, v2, ...], ...}}, ...]
    """
    try:
        gt_entries: list[dict] = json.loads(ground_truth_json)
    except (json.JSONDecodeError, TypeError):
        return ScoreResult(correct=False, normalized_prediction="")

    # Parse predicted calls
    pred_calls: list[tuple[str, dict]] = []
    for tc in tool_calls:
        fn = tc.get("function", {})
        name = fn.get("name", "")
        raw_args = fn.get("arguments", {})
        args = raw_args if isinstance(raw_args, dict) else {}
        pred_calls.append((name, args))

    # Every required GT call must be satisfied by a distinct predicted call
    used: set[int] = set()
    for gt_entry in gt_entries:
        matched = False
        for pi, (pname, pargs) in enumerate(pred_calls):
            if pi in used:
                continue
            if _call_matches_gt(pname, pargs, gt_entry):
                used.add(pi)
                matched = True
                break
        if not matched:
            summary = json.dumps([{"name": n, "args": a} for n, a in pred_calls], ensure_ascii=False)
            return ScoreResult(correct=False, normalized_prediction=summary)

    summary = json.dumps([{"name": n, "args": a} for n, a in pred_calls], ensure_ascii=False)
    return ScoreResult(correct=True, normalized_prediction=summary)
