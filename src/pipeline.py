import asyncio
from typing import TypeVar

from pydantic import BaseModel

from src.llm_client import LLMClient
from src.logger import get_logger
from src.router import PromptRouter
from src.validators import validate_response

from src.schemas import (
    ExtractionResult,
    ClassificationResult,
    StructuredResult,
    GenerationResult,
    SelfCheckResult,
    TextAnalysis,
    PipelineResult,
)

from src.prompts.extraction import (
    EXTRACTION_SYSTEM_PROMPT,
    build_extraction_prompt,
)

from src.prompts.classification import (
    CLASSIFICATION_SYSTEM_PROMPT,
    build_classification_prompt,
)

from src.prompts.structuring import (
    STRUCTURING_SYSTEM_PROMPT,
    build_structuring_prompt,
)

from src.prompts.generation import build_generation_prompt

from src.prompts.self_check import (
    SELF_CHECK_SYSTEM_PROMPT,
    build_self_check_prompt,
)


T = TypeVar("T", bound=BaseModel)

logger = get_logger()

class TextAnalysisPipeline:

    def __init__(
        self,
        client: LLMClient,
        request_delay: float = 5,
    ):
        self.client = client
        self.router = PromptRouter()
        self.request_delay = request_delay

    async def _execute_step(
            self,
            prompt: str,
            system_prompt: str,
            schema: type[T],
    ) -> T:
        step_name = schema.__name__

        logger.info("[%s] START", step_name)
        logger.debug("[%s] Input:\n%s", step_name, prompt)

        try:
            response = await self.client.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=0.1,
                max_tokens=1024,
            )

            logger.debug(
                "[%s] Raw response:\n%s",
                step_name,
                response,
            )

            result = validate_response(response, schema)

        except Exception as exc:
            logger.error(
                "[%s] FAILED: %s",
                step_name,
                exc,
            )
            raise


        logger.info(
            "[%s] Result:\n%s",
            step_name,
            result.model_dump_json(indent=2),
        )

        return result

    async def extract_meaning(
        self,
        text: str,
    ) -> ExtractionResult:

        return await self._execute_step(
            prompt=build_extraction_prompt(text),
            system_prompt=EXTRACTION_SYSTEM_PROMPT,
            schema=ExtractionResult,
        )

    async def classify_request(
        self,
        text: str,
        extraction: ExtractionResult,
    ) -> ClassificationResult:

        return await self._execute_step(
            prompt=build_classification_prompt(
                text,
                extraction,
            ),
            system_prompt=CLASSIFICATION_SYSTEM_PROMPT,
            schema=ClassificationResult,
        )

    async def build_structured_fields(
        self,
        text: str,
        extraction: ExtractionResult,
        classification: ClassificationResult,
    ) -> StructuredResult:

        return await self._execute_step(
            prompt=build_structuring_prompt(
                text,
                extraction,
                classification,
            ),
            system_prompt=STRUCTURING_SYSTEM_PROMPT,
            schema=StructuredResult,
        )

    async def generate_answer(
        self,
        text: str,
        classification: ClassificationResult,
        structured: StructuredResult,
    ) -> GenerationResult:

        return await self._execute_step(
            prompt=build_generation_prompt(
                text,
                classification,
                structured,
            ),
            system_prompt=self.router.route(
                classification.category,
            ),
            schema=GenerationResult,
        )

    async def self_check(
        self,
        text: str,
        extraction: ExtractionResult,
        analysis: TextAnalysis,
    ) -> SelfCheckResult:

        return await self._execute_step(
            prompt=build_self_check_prompt(
                text,
                extraction,
                analysis,
            ),
            system_prompt=SELF_CHECK_SYSTEM_PROMPT,
            schema=SelfCheckResult,
        )

    async def analyze(
        self,
        text: str,
    ) -> PipelineResult:

        if not text.strip():
            raise ValueError("Text must not be empty")

        extraction = await self.extract_meaning(text)

        await asyncio.sleep(self.request_delay)

        classification = await self.classify_request(
            text,
            extraction,
        )

        await asyncio.sleep(self.request_delay)

        structured = await self.build_structured_fields(
            text,
            extraction,
            classification,
        )

        await asyncio.sleep(self.request_delay)

        generation = await self.generate_answer(
            text,
            classification,
            structured,
        )

        analysis = TextAnalysis(
            **classification.model_dump(),
            **structured.model_dump(),
            **generation.model_dump(),
        )

        await asyncio.sleep(self.request_delay)

        check = await self.self_check(
            text,
            extraction,
            analysis,
        )

        return PipelineResult(
            extraction=extraction,
            analysis=analysis,
            self_check=check,
        )