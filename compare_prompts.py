import asyncio
import json
from pathlib import Path
from time import perf_counter

from main import TEST_TEXTS
from src.llm_client import LLMClient
from src.pipeline import TextAnalysisPipeline
from src.prompts import PROMPT_TEMPLATES


async def compare_prompts(
    pipeline: TextAnalysisPipeline,
    delay: float = 5,
) -> list[dict]:
    results = []

    for text_id, text in enumerate(TEST_TEXTS, start=1):
        for template_name in PROMPT_TEMPLATES:
            print(f"Text: {text_id} | Prompt: {template_name}")

            start = perf_counter()

            try:
                result = await pipeline.analyze(
                    text=text,
                    template_name=template_name,
                )

                results.append(
                    {
                        "text_id": text_id,
                        "template": template_name,
                        "original_text": text.strip(),
                        "success": True,
                        "duration": round(perf_counter() - start, 3),
                        "result": result.model_dump(),
                    }
                )

            except Exception as exc:
                results.append(
                    {
                        "text_id": text_id,
                        "template": template_name,
                        "original_text": text.strip(),
                        "success": False,
                        "duration": round(perf_counter() - start, 3),
                        "error": str(exc),
                    }
                )

            await asyncio.sleep(delay)

    return results


def print_results(results: list[dict]) -> None:
    for item in results:
        print("=" * 70)
        print(f"Text ID: {item['text_id']}")
        print(f"Template: {item['template']}")
        print(f"Duration: {item['duration']} sec")

        if not item["success"]:
            print(f"Error: {item['error']}")
            continue

        result = item["result"]

        print(f"\nSummary:\n{result['short_summary']}")

        print("\nKey points:")
        for index, thought in enumerate(result["key_thoughts"], start=1):
            print(f"{index}. {thought}")

        print(f"\nHelpful response:\n" f"{result['short_helpful_response']}")


def save_results(results: list[dict]) -> None:
    Path("prompt_comparison.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )


async def main():
    client = LLMClient()
    pipeline = TextAnalysisPipeline(client)

    results = await compare_prompts(pipeline)

    print_results(results)
    save_results(results)


if __name__ == "__main__":
    asyncio.run(main())
