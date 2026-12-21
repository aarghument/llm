from src.exceptions import (
    InvalidJSONError,
    LLMAPIError,
    LLMResponseError,
)


def test_invalid_json_is_response_error():
    assert issubclass(InvalidJSONError, LLMResponseError)
    assert not issubclass(InvalidJSONError, LLMAPIError)
