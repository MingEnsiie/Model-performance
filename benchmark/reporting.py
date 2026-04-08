from collections import defaultdict


def summarize_results(rows: list[dict]) -> dict[str, dict]:
    grouped: dict[str, dict[str, float]] = defaultdict(lambda: {"count": 0, "correct": 0, "speed_total": 0.0})
    for row in rows:
        group = grouped[row["benchmark"]]
        group["count"] += 1
        group["correct"] += 1 if row.get("correct") else 0
        group["speed_total"] += float(row.get("tokens_per_second", 0.0))

    report = {}
    for benchmark, group in grouped.items():
        count = group["count"] or 1
        report[benchmark] = {
            "accuracy": group["correct"] / count,
            "avg_tokens_per_second": group["speed_total"] / count,
            "samples": group["count"],
        }
    return report
