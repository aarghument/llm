import asyncio

from pydantic import ValidationError

from src.llm_client import LLMClient
from src.prompts import SYSTEM_PROMPT, build_prompt
from src.schemas import TextAnalysis


class TextAnalysisPipeline:
    def __init__(self, client: LLMClient):
        self.client = client

    async def analyze(
        self,
        text: str,
        template_name: str = "zero_shot",
        max_attempts: int = 3,
    ) -> TextAnalysis:
        if not text.strip():
            raise ValueError("Text cannot be empty")

        prompt = build_prompt(text, template_name)

        for attempt in range(max_attempts):
            response = await self.client.generate(
                prompt=prompt,
                system_prompt=SYSTEM_PROMPT,
            )

            response = response.strip()

            # Обработка случая, когда модель возвращает Markdown.
            if response.startswith("```"):
                response = response.removeprefix("```json")
                response = response.removeprefix("```")
                response = response.removesuffix("```").strip()

            try:
                return TextAnalysis.model_validate_json(response)

            except ValidationError as exc:
                if attempt == max_attempts - 1:
                    raise

                prompt += f"\nПредыдущий ответ не прошёл валидацию: {exc}." "\nИсправь ошибки и верни корректный JSON."

                await asyncio.sleep(5)
