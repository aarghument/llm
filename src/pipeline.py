import asyncio

from src.llm_client import LLMClient

from src.prompts.classification import (
    CLASSIFICATION_SYSTEM_PROMPT,
    build_classification_prompt
)
from src.prompts.generation import build_generation_prompt
from src.router import PromptRouter
from src.schemas import (
    ClassificationResult,
    GenerationResult,
    TextAnalysis,
)
from src.validators import validate_response


class TextAnalysisPipeline:
    def __init__(
        self,
        client: LLMClient,
        request_delay: float = 5,
    ):
        self.client = client
        self.router = PromptRouter()
        self.request_delay = request_delay

    async def classify(
        self,
        text: str,
    ) -> ClassificationResult:
        if not text.strip():
            raise ValueError("Исходный текст не должен быть пустым")

        response = await self.client.generate(
            prompt=build_classification_prompt(text),
            system_prompt=CLASSIFICATION_SYSTEM_PROMPT,
            temperature=0.1,
            max_tokens=1024,
        )

        return validate_response(
            response,
            ClassificationResult,
        )

    async def generate_answer(
        self,
        text: str,
        classification: ClassificationResult,
    ) -> GenerationResult:
        system_prompt = self.router.route(classification.category)

        user_prompt = build_generation_prompt(
            text=text,
            classification=classification,
        )

        response = await self.client.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.1,
            max_tokens=1024,
        )

        return validate_response(
            response,
            GenerationResult,
        )

    async def analyze(self, text: str) -> TextAnalysis:
        classification = await self.classify(text)

        await asyncio.sleep(self.request_delay)

        generation = await self.generate_answer(
            text,
            classification,
        )

        return TextAnalysis(
            **classification.model_dump(),
            **generation.model_dump(),
        )
