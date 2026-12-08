import json
from pathlib import Path
from statistics import mean


def calculate_metrics(results: list[dict]) -> dict:
    metrics = {}

    for template in dict.fromkeys(item["template"] for item in results):
        items = [item for item in results if item["template"] == template]

        successful = [item for item in items if item["success"]]

        metrics[template] = {
            "total_requests": len(items),
            "successful_requests": len(successful),
            "failed_requests": len(items) - len(successful),
            "success_rate": round(len(successful) / len(items) * 100, 2),
            "avg_duration": round(mean(item["duration"] for item in successful), 3) if successful else None,
            "avg_summary_words": (
                round(mean(len(item["result"]["short_summary"].split()) for item in successful), 2)
                if successful
                else None
            ),
            "avg_response_words": (
                round(mean(len(item["result"]["short_helpful_response"].split()) for item in successful), 2)
                if successful
                else None
            ),
        }

    return metrics


if __name__ == "__main__":
    results = json.loads(Path("prompt_comparison.json").read_text(encoding="utf-8"))

    metrics = calculate_metrics(results)

    print(json.dumps(metrics, ensure_ascii=False, indent=4))

    Path("prompt_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )
