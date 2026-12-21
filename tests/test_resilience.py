import json

import pytest

from src.exceptions import (
    InvalidJSONError,
    TemporaryAPIError,
)
from src.schemas import ExtractionResult


@pytest.mark.asyncio
async def test_empty_response_fallback(pipeline, client):
    client.generate.side_effect = [
        "",
        json.dumps({"meaning": "Проблема авторизации"}),
    ]

    result = await pipeline._execute_step(
        prompt="Test",
        system_prompt="Role",
        schema=ExtractionResult,
    )

    assert result.meaning == "Проблема авторизации"
    assert client.generate.await_count == 2


@pytest.mark.asyncio
async def test_invalid_json_fallback(pipeline, client):
    client.generate.side_effect = [
        "{invalid json",
        json.dumps({"meaning": "Проблема авторизации"}),
    ]

    result = await pipeline._execute_step(
        prompt="Test",
        system_prompt="Role",
        schema=ExtractionResult,
    )

    assert result.meaning == "Проблема авторизации"
    assert client.generate.await_count == 2


@pytest.mark.asyncio
async def test_invalid_schema_fallback(pipeline, client):
    client.generate.side_effect = [
        json.dumps({"unknown_field": "value"}),
        json.dumps({"meaning": "Проблема авторизации"}),
    ]

    result = await pipeline._execute_step(
        prompt="Test",
        system_prompt="Role",
        schema=ExtractionResult,
    )

    assert result.meaning == "Проблема авторизации"
    assert client.generate.await_count == 2


@pytest.mark.asyncio
async def test_fallback_exhausted(pipeline, client):
    client.generate.side_effect = [
        "{invalid",
        "{invalid",
        "{invalid",
    ]

    with pytest.raises(InvalidJSONError):
        await pipeline._execute_step(
            prompt="Test",
            system_prompt="Role",
            schema=ExtractionResult,
        )

    assert client.generate.await_count == 3


@pytest.mark.asyncio
async def test_api_unavailable_returns_partial_result(pipeline, client):
    client.generate.side_effect = [
        json.dumps({"meaning": "Проблема авторизации"}),
        TemporaryAPIError("Service unavailable", retry_after=1),
    ]

    result = await pipeline.analyze("Не могу войти в личный кабинет")

    assert result.status.value == "partial"
    assert "extract_meaning" in result.completed_steps
    assert result.classification is None
    assert result.errors[0].step == "classify_request"
