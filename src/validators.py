import json
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from src.exceptions import (
    EmptyResponseError,
    InvalidJSONError,
    InvalidSchemaError,
    ResponseTooLongError,
)

T = TypeVar("T", bound=BaseModel)

MAX_RESPONSE_LENGTH = 500


def validate_response(
    response: str,
    schema: type[T],
) -> T:

    if not response or not response.strip():
        raise EmptyResponseError("Model returned an empty response")

    response = response.strip()

    if len(response) > MAX_RESPONSE_LENGTH:
        raise ResponseTooLongError(f"Response contains {len(response)} characters. " f"Maximum: {MAX_RESPONSE_LENGTH}")

    try:
        json.loads(response)

    except json.JSONDecodeError as exc:
        raise InvalidJSONError(f"Invalid JSON at line {exc.lineno}, " f"column {exc.colno}: {exc.msg}") from exc

    try:
        return schema.model_validate_json(response)

    except ValidationError as exc:
        errors = exc.errors()

        messages = []

        for error in errors:
            field = ".".join(map(str, error["loc"])) or "response"

            messages.append(f"{field}: {error['msg']}")

        message = "\n".join(messages)

        if any(error["type"] == "string_too_long" for error in errors):
            raise ResponseTooLongError(message) from exc

        raise InvalidSchemaError(message) from exc
