import asyncio
import json
from pathlib import Path

from src.llm_client import LLMClient
from src.pipeline import TextAnalysisPipeline
from src.schemas import TextAnalysis

TEST_TEXTS = [
    (
        "Асинхронное программирование в Python позволяет "
        "выполнять несколько задач конкурентно. Библиотека "
        "asyncio предоставляет event loop, корутины и задачи. "
        "Асинхронность особенно эффективна при выполнении "
        "сетевых запросов и других операций ввода-вывода."
    ),
    (
        "Клиент заказал ноутбук в интернет-магазине неделю назад. "
        "Заказ должен был быть доставлен вчера, однако курьер "
        "не приехал. Клиент не получил уведомление о задержке "
        "и хочет узнать актуальный статус своего заказа."
    ),
    (
        "Команда разработчиков столкнулась с проблемами "
        "производительности PostgreSQL. Некоторые запросы "
        "выполняются более 10 секунд. Мониторинг показал "
        "высокую нагрузку на CPU и отсутствие индексов "
        "на часто используемых столбцах."
    ),
    ("""
        Команда не успевает завершить проект к установленному сроку.
        Требования регулярно меняются, задачи недостаточно
        детализированы, а разработчики тратят много времени
        на исправление ошибок. Руководитель предлагает пересмотреть
        приоритеты, зафиксировать требования к MVP и проводить
        регулярные встречи для обсуждения прогресса.
        """),
    ("""
        Сервер регулярно перегружается в вечернее время.
        Количество пользователей выросло вдвое.
        Необходимо масштабировать инфраструктуру.
        """),
    ("""
        Уже третий день пытаюсь разобраться, почему приложение работает
        локально, но постоянно падает в Docker. Перепробовал разные
        версии Python, пересобирал контейнеры и проверял зависимости.
        В логах периодически появляются ошибки подключения к базе.
        Кажется, проблема связана с сетевыми настройками или переменными
        окружения, но пока не получается найти точную причину.
        """),
]


def print_result(index: int, result: TextAnalysis) -> None:
    print("=" * 70)
    print(f"ТЕКСТ №{index}")
    print("=" * 70)

    print("\nКраткое содержание:")
    print(result.short_summary)

    print("\nКлючевые мысли:")
    for number, thought in enumerate(result.key_thoughts, start=1):
        print(f"  {number}. {thought}")

    print("\nПолезный ответ:")
    print(result.short_helpful_response)

    print()


def save_results(
    results: list[dict],
    filename: str = "results.json",
) -> None:
    Path(filename).write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )


async def main():
    client = LLMClient()
    pipeline = TextAnalysisPipeline(client)

    responses = []

    for text in TEST_TEXTS:
        try:
            response = await pipeline.analyze(text)
            responses.append(response)
        except Exception as exc:
            responses.append(exc)

        await asyncio.sleep(2)

    results = []

    for index, (text, response) in enumerate(
        zip(TEST_TEXTS, responses),
        start=1,
    ):
        if isinstance(response, BaseException):
            print(f"Ошибка обработки текста №{index}: {response}")

            results.append(
                {
                    "id": index,
                    "original_text": text.strip(),
                    "error": str(response),
                }
            )
            continue

        print_result(index, response)

        results.append(
            {
                "id": index,
                "original_text": text.strip(),
                **response.model_dump(),
            }
        )

    save_results(results)

    print("Результаты сохранены в results.json")


if __name__ == "__main__":
    asyncio.run(main())
