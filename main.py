import asyncio
import json
from pathlib import Path
from time import perf_counter

from src.llm_client import LLMClient
from src.pipeline import TextAnalysisPipeline
from src.test_texts import TEST_TEXTS


async def main():
    client = LLMClient()

    pipeline = TextAnalysisPipeline(
        client=client,
        request_delay=5,
    )

    results = []

    for index, item in enumerate(TEST_TEXTS, start=1):
        text = item["text"]
        started_at = perf_counter()

        result = {
            "text_id": index,
            "original_text": text,
        }

        try:
            response = await pipeline.analyze(text)

            result.update({
                "success": True,
                "quality_passed": response.self_check.is_valid,
                "result": response.model_dump(mode="json"),
            })

        except Exception as exc:
            result.update({
                "success": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })

        result["duration"] = round(
            perf_counter() - started_at,
            2,
        )

        results.append(result)

        print(json.dumps(
            result,
            ensure_ascii=False,
            indent=4,
        ))

        Path("results_day5.json").write_text(
            json.dumps(
                results,
                ensure_ascii=False,
                indent=4,
            ),
            encoding="utf-8",
        )

        await asyncio.sleep(5)


if __name__ == "__main__":
    asyncio.run(main())