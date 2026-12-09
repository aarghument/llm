from src.prompts.generation import (
    BASE_GENERATION_PROMPT,
    COMPLAINT_PROMPT,
    FEEDBACK_PROMPT,
    GENERAL_QUESTION_PROMPT,
    SALES_PROMPT,
    SUPPORT_PROMPT,
)
from src.schemas import Category


class PromptRouter:
    def __init__(self):
        self.routes = {
            Category.SUPPORT: SUPPORT_PROMPT,
            Category.FEEDBACK: FEEDBACK_PROMPT,
            Category.COMPLAINT: COMPLAINT_PROMPT,
            Category.SALES: SALES_PROMPT,
            Category.GENERAL_QUESTION: GENERAL_QUESTION_PROMPT,
        }

    def route(self, category: Category) -> str:
        if category not in self.routes:
            raise ValueError(f"Unsupported category: {category}")

        return f"{BASE_GENERATION_PROMPT}\n" f"{self.routes[category]}"
