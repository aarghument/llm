import json
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from src.exceptions import InvalidJSONError, InvalidSchemaError

T = TypeVar("T", bound=BaseModel)


def validate_response(
    response: str,
    schema: type[T],
) -> T:
    try:
        data = json.loads(response.strip())

    except json.JSONDecodeError as exc:
        raise InvalidJSONError(
            f"Модель вернула невалидный JSON. "
            f"Строка: {exc.lineno}, "
            f"столбец: {exc.colno}. "
            f"Причина: {exc.msg}"
        ) from exc

    try:
        return schema.model_validate(data)

    except ValidationError as exc:
        errors = []

        for error in exc.errors():
            field = ".".join(map(str, error["loc"]))
            field = field or "response"

            errors.append(f"{field}: {error['msg']}")

        raise InvalidSchemaError(f"Ответ не соответствует схеме " f"{schema.__name__}:\n" + "\n".join(errors)) from exc
