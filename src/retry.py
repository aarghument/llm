import logging

from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from src.exceptions import TemporaryAPIError

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3

backoff = wait_random_exponential(
    multiplier=2,
    min=2,
    max=30,
)


def wait_before_retry(
    retry_state: RetryCallState,
) -> float:
    delay = backoff(retry_state)

    if retry_state.outcome is not None:
        exc = retry_state.outcome.exception()

        if isinstance(exc, TemporaryAPIError):
            if exc.retry_after is not None:
                delay = max(delay, exc.retry_after)

    return delay


def log_retry(retry_state: RetryCallState):
    logger.warning(
        "[RETRY] Attempt %s/%s failed. " "Next attempt in %.2f sec. Error: %s",
        retry_state.attempt_number,
        MAX_ATTEMPTS,
        retry_state.next_action.sleep,
        retry_state.outcome.exception(),
    )


api_retry = retry(
    retry=retry_if_exception_type(TemporaryAPIError),
    stop=stop_after_attempt(MAX_ATTEMPTS),
    wait=wait_before_retry,
    before_sleep=log_retry,
    reraise=True,
)
