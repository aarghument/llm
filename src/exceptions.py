class LLMResponseError(Exception):
    pass


class InvalidJSONError(LLMResponseError):
    pass


class InvalidSchemaError(LLMResponseError):
    pass
