import asyncio
import json
import logging
from pathlib import Path
from time import perf_counter

from demo.loader import load_test_texts
from src.llm_client import LLMClient
from src.logger import get_logger
from src.pipeline import TextAnalysisPipeline
from src.schemas import PipelineStatus

logger = logging.getLogger(__name__)

REQUEST_DELAY = 5
RESULTS_PATH = Path("results.json")
METRICS_PATH = Path("metrics.json")
TEST_TEXTS = load_test_texts()


def save_json(path: Path, data: dict | list) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )


def calculate_metrics(results: list[dict]) -> dict:
    total = len(results)

    statuses = {status.value: sum(item["status"] == status.value for item in results) for status in PipelineStatus}

    classified = [item for item in results if item["actual_category"] is not None]

    checked = [item for item in results if item["quality_passed"] is not None]

    correct = sum(item["category_correct"] for item in classified)

    quality_passed = sum(item["quality_passed"] for item in checked)

    fully_passed = sum(
        item["status"] == PipelineStatus.SUCCESS.value and item["category_correct"] is True for item in results
    )

    def ratio(value: int, count: int) -> float | None:
        return round(value / count, 4) if count else None

    return {
        "total": total,
        **statuses,
        "success_rate": ratio(
            statuses[PipelineStatus.SUCCESS.value],
            total,
        ),
        "classification_accuracy": ratio(
            correct,
            len(classified),
        ),
        "classification_coverage": ratio(
            len(classified),
            total,
        ),
        "self_check_pass_rate": ratio(
            quality_passed,
            len(checked),
        ),
        "self_check_coverage": ratio(
            len(checked),
            total,
        ),
        "end_to_end_pass_rate": ratio(
            fully_passed,
            total,
        ),
        "average_duration": (
            round(
                sum(item["duration"] for item in results) / total,
                2,
            )
            if total
            else None
        ),
    }


async def process_text(
    pipeline: TextAnalysisPipeline,
    item: dict,
    index: int,
) -> dict:
    text = item["text"]
    expected = item["expected_category"]

    started_at = perf_counter()
    logger.info(
        "SCENARIO %d/%d: %s",
        index,
        len(TEST_TEXTS),
        item["name"],
    )
    logger.info("TEST %d/%d", index, len(TEST_TEXTS))
    logger.info("Input: %s", text)
    logger.info("Expected category: %s", expected.value)

    result = {
        "text_id": index,
        "original_text": text,
        "expected_category": expected.value,
        "actual_category": None,
        "category_correct": None,
        "quality_passed": None,
        "status": PipelineStatus.FAILED.value,
        "completed_steps": [],
        "errors": [],
        "result": None,
    }

    try:
        response = await pipeline.analyze(text)

        classification = response.classification
        self_check = response.self_check

        result.update(
            {
                "status": response.status.value,
                "completed_steps": response.completed_steps,
                "actual_category": (classification.category.value if classification else None),
                "category_correct": (classification.category == expected if classification else None),
                "quality_passed": (self_check.is_valid if self_check else None),
                "errors": [error.model_dump(mode="json") for error in response.errors],
                "result": response.model_dump(mode="json"),
            }
        )

    except Exception as exc:
        logger.exception("[MAIN] Unexpected pipeline error")

        result["errors"].append(
            {
                "step": "main",
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
        )

    result["duration"] = round(
        perf_counter() - started_at,
        2,
    )

    logger.info("Status: %s", result["status"])
    logger.info("Actual category: %s", result["actual_category"])
    logger.info("Category correct: %s", result["category_correct"])
    logger.info("Self-check passed: %s", result["quality_passed"])

    logger.info(
        "Completed steps: %d/5",
        len(result["completed_steps"]),
    )

    logger.info("Duration: %.2f sec", result["duration"])

    for error in result["errors"]:
        logger.error(
            "[%s] %s: %s",
            error["step"],
            error["error_type"],
            error["message"],
        )

    return result


async def main():
    logger = get_logger()

    client = LLMClient()

    pipeline = TextAnalysisPipeline(
        client=client,
        request_delay=REQUEST_DELAY,
    )

    results = []

    for index, item in enumerate(TEST_TEXTS, start=1):
        result = await process_text(
            pipeline=pipeline,
            item=item,
            index=index,
        )

        results.append(result)

        save_json(RESULTS_PATH, results)
        save_json(METRICS_PATH, calculate_metrics(results))

        if index < len(TEST_TEXTS):
            await asyncio.sleep(REQUEST_DELAY)

    metrics = calculate_metrics(results)

    logger.info(
        "FINAL METRICS:\n%s",
        json.dumps(metrics, ensure_ascii=False, indent=4),
    )

    save_json(METRICS_PATH, metrics)


if __name__ == "__main__":
    asyncio.run(main())
