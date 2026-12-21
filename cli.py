import argparse
import asyncio
import sys
from pathlib import Path

from src.llm_client import LLMClient
from src.pipeline import TextAnalysisPipeline
from src.schemas import PipelineStatus


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LLM Request Analyzer",
    )

    source = parser.add_mutually_exclusive_group(
        required=True,
    )

    source.add_argument(
        "--text",
        type=str,
        help="Text to analyze",
    )

    source.add_argument(
        "--file",
        type=Path,
        help="Path to input text file",
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="Path to output JSON file",
    )

    return parser.parse_args()


async def main() -> int:
    args = parse_args()

    text = args.text if args.text is not None else args.file.read_text(encoding="utf-8")

    if not text.strip():
        print("Input text must not be empty", file=sys.stderr)
        return 1

    pipeline = TextAnalysisPipeline(
        client=LLMClient(),
        request_delay=5,
    )

    result = await pipeline.analyze(text)

    output = result.model_dump_json(indent=4)

    if args.output:
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        args.output.write_text(
            output,
            encoding="utf-8",
        )
    else:
        print(output)

    return {
        PipelineStatus.SUCCESS: 0,
        PipelineStatus.FAILED: 1,
        PipelineStatus.PARTIAL: 2,
        PipelineStatus.REVIEW_REQUIRED: 3,
    }[result.status]


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
