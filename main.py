import asyncio
import json
from pathlib import Path
from time import perf_counter

from src.llm_client import LLMClient
from src.pipeline import TextAnalysisPipeline
from src.test_texts import TEST_TEXTS


async def main():
    client = LLMClient()
    pipeline = TextAnalysisPipeline(client)

    results = []

    for index, item in enumerate(TEST_TEXTS, start=1):
        text = item["text"]
        expected = item["expected_category"]

        start = perf_counter()

        result = {
            "text_id": index,
            "original_text": text,
            "expected_category": expected.value,
        }

        try:
            classification = await pipeline.classify(text)

            result.update({
                "classification_success": True,
                "classification_correct": (
                    classification.category == expected
                ),
                "classification": classification.model_dump(
                    mode="json"
                ),
                "selected_route": classification.category.value,
            })

            await asyncio.sleep(5)

            generation = await pipeline.generate_answer(
                text,
                classification,
            )

            result.update({
                "success": True,
                "final_answer": generation.final_answer,
            })

        except Exception as exc:
            result.update({
                "success": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })

        result["duration"] = round(
            perf_counter() - start,
            3,
        )

        results.append(result)

        print(json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        ))

        Path("results.json").write_text(
            json.dumps(
                results,
                ensure_ascii=False,
                indent=4,
            ),
            encoding="utf-8",
        )

        await asyncio.sleep(5)

    classified = [
        item for item in results
        if item.get("classification_success")
    ]

    correct = sum(
        item["classification_correct"]
        for item in classified
    )

    successful = sum(
        item["success"] for item in results
    )

    accuracy = (
        correct / len(classified)
        if classified else None
    )

    metrics = {
        "total": len(results),
        "classified": len(classified),
        "correct_classifications": correct,
        "classification_accuracy": accuracy,
        "classification_coverage": (
            len(classified) / len(results)
            if results else 0
        ),
        "successful_pipelines": successful,
        "failed_pipelines": len(results) - successful,
    }

    print("\nMETRICS:")
    print(json.dumps(
        metrics,
        ensure_ascii=False,
        indent=4,
    ))

    Path("metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )


if __name__ == "__main__":
    asyncio.run(main())