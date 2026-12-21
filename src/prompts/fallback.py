from string import Template

FALLBACK_TEMPLATE = Template("""
Предыдущий ответ не прошёл проверку.

Ошибка:
$error

Выполни исходную задачу повторно.
Исправь указанную ошибку.

Правила:
- верни только валидный JSON;
- заполни все обязательные поля;
- соблюдай типы данных;
- соблюдай ограничения длины;
- не добавляй Markdown и пояснения;
- используй короткие формулировки.
""")


def build_fallback_prompt(
    system_prompt: str,
    error: Exception,
) -> str:

    correction = FALLBACK_TEMPLATE.substitute(
        error=str(error)[:500],
    )

    return f"{system_prompt}\n\n{correction}"
