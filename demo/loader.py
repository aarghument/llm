import json
from pathlib import Path
from typing import Any

from src.schemas import Category

INPUTS_PATH = Path(__file__).parent / "inputs.json"


def load_test_texts() -> list[dict[str, Any]]:
    data = json.loads(INPUTS_PATH.read_text(encoding="utf-8"))

    for item in data:
        item["expected_category"] = Category(item["expected_category"])

    return data
