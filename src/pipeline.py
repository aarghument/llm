import asyncio
import logging
from time import perf_counter
from typing import TypeVar

from pydantic import BaseModel

from src.exceptions import (
    LLMAPIError,
    LLMError,
    LLMResponseError,
)
from src.llm_client import LLMClient
from src.logger import get_logger
from src.prompts.classification import (
    CLASSIFICATION_SYSTEM_PROMPT,
    build_classification_prompt,
)
from src.prompts.extraction import (
    EXTRACTION_SYSTEM_PROMPT,
    build_extraction_prompt,
)
from src.prompts.fallback import build_fallback_prompt
from src.prompts.generation import build_generation_prompt
from src.prompts.self_check import (
    SELF_CHECK_SYSTEM_PROMPT,
    build_self_check_prompt,
)
from src.prompts.structuring import (
    STRUCTURING_SYSTEM_PROMPT,
    build_structuring_prompt,
)
from src.retry import MAX_ATTEMPTS
from src.router import PromptRouter
from src.schemas import (
    ClassificationResult,
    ExtractionResult,
    GenerationResult,
    PipelineError,
    PipelineStatus,
    ResilientPipelineResult,
    SelfCheckResult,
    StructuredResult,
    TextAnalysis,
)
from src.validators import validate_response

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

logger = get_logger()


MAX_GENERATION_ATTEMPTS = 3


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
        started_at = perf_counter()
        current_system_prompt = system_prompt

        logger.info("[%s] START", step_name)

        for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
            try:
                response = await self.client.generate(
                    prompt=prompt,
                    system_prompt=current_system_prompt,
                    temperature=0.1,
                    max_tokens=1024,
                )

                result = validate_response(response, schema)

            except LLMAPIError as exc:
                logger.error("[%s] API FAILED: %s", step_name, exc)
                raise

            except LLMResponseError as exc:
                logger.warning(
                    "[%s] Attempt %d/%d failed: %s",
                    step_name,
                    attempt,
                    MAX_GENERATION_ATTEMPTS,
                    exc,
                )

                if attempt == MAX_GENERATION_ATTEMPTS:
                    logger.error("[%s] Fallback exhausted", step_name)
                    raise

                current_system_prompt = build_fallback_prompt(
                    system_prompt=system_prompt,
                    error=exc,
                )

                logger.info("[%s] Activating fallback prompt", step_name)

                await asyncio.sleep(self.request_delay)
                continue

            logger.info(
                "[%s] COMPLETED in %.2f sec. Fallback used: %s",
                step_name,
                perf_counter() - started_at,
                attempt > 1,
            )

            logger.info(
                "[%s] Result:\n%s",
                step_name,
                result.model_dump_json(indent=2),
            )

            return result

        raise RuntimeError("Generation attempts exhausted")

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
    ) -> ResilientPipelineResult:

        if not text.strip():
            raise ValueError("Text must not be empty")

        result = ResilientPipelineResult()

        step = "extract_meaning"

        try:
            result.extraction = await self.extract_meaning(text)
            result.completed_steps.append(step)

            await asyncio.sleep(self.request_delay)

            step = "classify_request"

            result.classification = await self.classify_request(
                text,
                result.extraction,
            )

            result.completed_steps.append(step)

            await asyncio.sleep(self.request_delay)

            step = "build_structured_fields"

            result.structured = await self.build_structured_fields(
                text,
                result.extraction,
                result.classification,
            )

            result.completed_steps.append(step)

            await asyncio.sleep(self.request_delay)

            step = "generate_final_answer"

            result.generation = await self.generate_answer(
                text,
                result.classification,
                result.structured,
            )

            result.completed_steps.append(step)

            result.analysis = TextAnalysis(
                **result.classification.model_dump(),
                **result.structured.model_dump(),
                **result.generation.model_dump(),
            )

            await asyncio.sleep(self.request_delay)

            step = "self_check"

            result.self_check = await self.self_check(
                text,
                result.extraction,
                result.analysis,
            )

            result.completed_steps.append(step)

            if result.self_check.is_valid:
                result.status = PipelineStatus.SUCCESS
            else:
                result.status = PipelineStatus.REVIEW_REQUIRED

                logger.warning(
                    "[SELF-CHECK] Issues: %s",
                    result.self_check.issues,
                )

        except LLMError as exc:
            result.errors.append(
                PipelineError(
                    step=step,
                    error_type=type(exc).__name__,
                    message=str(exc),
                )
            )

            result.status = PipelineStatus.PARTIAL if result.completed_steps else PipelineStatus.FAILED

            logger.error(
                "[PIPELINE] Step '%s' failed: %s",
                step,
                exc,
            )

            logger.warning(
                "[PIPELINE] Activating fallback mode",
            )

        logger.info(
            "[PIPELINE] Status: %s",
            result.status.value,
        )

        logger.info(
            "[PIPELINE] Completed steps: %s/5",
            len(result.completed_steps),
        )

        return result
