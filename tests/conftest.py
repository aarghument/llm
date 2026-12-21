from unittest.mock import AsyncMock

import pytest

from src.pipeline import TextAnalysisPipeline


@pytest.fixture
def client():
    return AsyncMock()


@pytest.fixture
def pipeline(client):
    return TextAnalysisPipeline(
        client=client,
        request_delay=0,
    )
