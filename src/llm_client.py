import os

from dotenv import load_dotenv
from gigachat import GigaChat
from gigachat.models import Chat, Messages, MessagesRole

load_dotenv()


class LLMClient:
    def __init__(self):
        self.client = GigaChat(
            credentials=os.environ["GIGACHAT_CREDENTIALS"],
            scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
            model=os.getenv("GIGACHAT_MODEL", "GigaChat"),
            verify_ssl_certs=False,
            timeout=60,
        )

    async def generate(
        self,
        prompt: str,
        system_prompt: str = "Ты полезный ассистент.",
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> str:
        payload = Chat(
            messages=[
                Messages(
                    role=MessagesRole.SYSTEM,
                    content=system_prompt,
                ),
                Messages(
                    role=MessagesRole.USER,
                    content=prompt,
                ),
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        response = await self.client.achat(payload)

        return response.choices[0].message.content
