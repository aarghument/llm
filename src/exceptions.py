class LLMResponseError(Exception):
    pass


class InvalidJSONError(LLMResponseError):
    pass


class InvalidSchemaError(LLMResponseError):
    pass


class LLMError(Exception):
    pass


class LLMAPIError(LLMError):
    pass


class TemporaryAPIError(LLMAPIError):
    def __init__(
        self,
        message: str,
        retry_after: float | None = None,
    ):
        super().__init__(message)
        self.retry_after = retry_after


class PermanentAPIError(LLMAPIError):
    pass


class EmptyResponseError(LLMResponseError):
    pass


class ResponseTooLongError(InvalidSchemaError):
    pass


class InvalidCompletionError(LLMResponseError):
    pass
