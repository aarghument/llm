from unittest.mock import AsyncMock

import pytest
from tenacity import wait_none

from src.exceptions import (
    PermanentAPIError,
    TemporaryAPIError,
)
from src.retry import api_retry


@pytest.mark.asyncio
async def test_retry_success():
    operation = AsyncMock(
        side_effect=[
            TemporaryAPIError("HTTP 503"),
            TemporaryAPIError("HTTP 429"),
            "Success",
        ]
    )

    wrapped = api_retry(operation)
    wrapped.retry.wait = wait_none()

    result = await wrapped()

    assert result == "Success"
    assert operation.await_count == 3


@pytest.mark.asyncio
async def test_retry_exhausted():
    operation = AsyncMock(side_effect=TemporaryAPIError("HTTP 503"))

    wrapped = api_retry(operation)
    wrapped.retry.wait = wait_none()

    with pytest.raises(TemporaryAPIError):
        await wrapped()

    assert operation.await_count == 3


@pytest.mark.asyncio
async def test_permanent_error_not_retried():
    operation = AsyncMock(side_effect=PermanentAPIError("HTTP 401"))

    wrapped = api_retry(operation)
    wrapped.retry.wait = wait_none()

    with pytest.raises(PermanentAPIError):
        await wrapped()

    assert operation.await_count == 1
