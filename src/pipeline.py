from src.llm_client import LLMClient
from src.prompts import SYSTEM_PROMPT
from src.schemas import TextAnalysis


class TextAnalysisPipeline:
    def __init__(self, client: LLMClient):
        self.client = client

    async def analyze(self, text: str) -> TextAnalysis:
        if not text.strip():
            raise ValueError("Text cannot be empty")

        response = await self.client.generate(
            prompt=text,
            system_prompt=SYSTEM_PROMPT,
        )

        response = response.strip()

        # Обработка случая, когда модель возвращает Markdown.
        if response.startswith("```"):
            response = response.removeprefix("```json")
            response = response.removeprefix("```")
            response = response.removesuffix("```").strip()

        return TextAnalysis.model_validate_json(response)
