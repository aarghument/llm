import logging
import os

import httpx
from dotenv import load_dotenv
from gigachat import GigaChat
from gigachat.exceptions import ResponseError
from gigachat.models import Chat, Messages, MessagesRole
from pydantic import ValidationError

from src.exceptions import (
    EmptyResponseError,
    InvalidCompletionError,
    PermanentAPIError,
    TemporaryAPIError,
)
from src.retry import api_retry

logger = logging.getLogger(__name__)

load_dotenv()


def get_status_code(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)

    if isinstance(status, int):
        return status

    response = getattr(exc, "response", None)

    if response is not None:
        status = getattr(response, "status_code", None)

        if isinstance(status, int):
            return status

    for arg in exc.args:
        if isinstance(arg, int) and 100 <= arg <= 599:
            return arg

    return None


def get_retry_after(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)

    headers = getattr(response, "headers", None)

    if headers is None:
        headers = getattr(exc, "headers", None)

    if headers is None:
        return None

    value = headers.get("Retry-After")

    if value is None:
        return None

    try:
        return max(0, float(value))
    except (ValueError, TypeError):
        return None


class LLMClient:
    def __init__(self):
        self.client = GigaChat(
            credentials=os.environ["GIGACHAT_CREDENTIALS"],
            scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
            model=os.getenv("GIGACHAT_MODEL", "GigaChat"),
            verify_ssl_certs=False,
            timeout=60,
        )

    @api_retry
    async def generate(
        self,
        prompt: str,
        system_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:

        payload = Chat(
            messages=[
                Messages(
                    role=MessagesRole.SYSTEM,
                    content=system_prompt,
                ),
                Messages(
                    role=MessagesRole.USER,
                    content=prompt,
                ),
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        logger.debug("[API] Sending request")

        try:
            response = await self.client.achat(payload)

        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            raise TemporaryAPIError(f"Network error: {exc}") from exc

        except (ResponseError, httpx.HTTPStatusError) as exc:
            status = get_status_code(exc)

            if status in {408, 429} or (status is not None and 500 <= status <= 599):
                raise TemporaryAPIError(
                    f"Temporary API error: HTTP {status}",
                    retry_after=get_retry_after(exc),
                ) from exc

            raise PermanentAPIError(f"API error: HTTP {status}. {exc}") from exc

        except ValidationError as exc:
            raise InvalidCompletionError(f"Invalid GigaChat completion: {exc}") from exc

        if not response.choices:
            raise EmptyResponseError("API returned no choices")

        content = response.choices[0].message.content

        if not content or not content.strip():
            raise EmptyResponseError("Model returned empty content")

        logger.debug("[API] Response received")

        return content
