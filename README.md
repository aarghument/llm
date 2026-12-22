# LLM Request Analyzer

Интеллектуальная система анализа и обработки пользовательских обращений на базе GigaChat API.

Проект демонстрирует построение многоэтапного LLM-пайплайна с классификацией запросов, динамической маршрутизацией промптов, структурированной генерацией, валидацией результатов и механизмами отказоустойчивости.


## Технологии

| Технология   | Назначение             |
|--------------|------------------------|
| Python 3.11+ | Основной язык          |
| GigaChat SDK | Взаимодействие с LLM   |
| asyncio      | Асинхронное выполнение |
| Pydantic v2  | Валидация данных       |
| Tenacity     | Retry-механизм         |

## Архитектура

Обработка каждого обращения состоит из пяти последовательных этапов:

1. **Extract meaning** — извлечение основного смысла обращения.
2. **Classify request** — определение категории, тональности и намерения пользователя.
3. **Build structured fields** — формирование краткого содержания и ключевых мыслей.
4. **Generate final answer** — генерация ответа с использованием специализированного промпта.
5. **Self-check** — проверка качества и согласованности результата.

```mermaid
flowchart TD
    A[User request] --> B[Extract meaning]
    B --> C[Classify request]
    C --> D[Build structured fields]
    D --> E[Prompt Router]
    E --> F[Generate final answer]
    F --> G[Self-check]
    G --> H{Result valid?}
    H -->|Yes| I[Success]
    H -->|No| J[Review required]
```

Каждый этап использует отдельный role-based промпт и Pydantic-схему.

## Категории запросов

| Категория        | Описание                     |
|------------------|------------------------------|
| support          | Запрос технической поддержки |
| feedback         | Отзывы и предложения         |
| complaint        | Жалобы и претензии           |
| sales            | Вопросы о покупке и тарифах  |
| general_question | Общие информационные вопросы |

На основании категории PromptRouter выбирает специализированный системный промпт для генерации ответа.

## Отказоустойчивость

Система разделяет временные ошибки API и ошибки содержимого ответа модели.

Временные ошибки API обрабатываются с помощью ограниченного количества повторных попыток и exponential backoff.

При пустом ответе, невалидном JSON, отсутствующих полях или нарушении ограничений длины используется fallback prompt.

Если восстановление невозможно, система сохраняет результаты успешно завершённых этапов.

Возможные статусы:

| Status | Description |
|---|---|
| success | Все этапы завершены, self-check пройден |
| partial | Часть этапов завершена |
| failed | Обработка завершилась ошибкой до первого успешного этапа |
| review_required | Self-check обнаружил проблемы |


## Установка

### 1. Создание виртуального окружения

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### 2. Установка зависимостей

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```


### 3. Настройка работы с гигачатом

Получите Authorization Key в личном кабинете GigaChat API.

Создайте файл `.env` на основе `.env.example`.

Windows:

```powershell
Copy-Item .env.example .env
```

Linux / macOS:

```bash
cp .env.example .env
```


Для работы с библиотекой вам понадобится ключ авторизации API.

Чтобы получить ключ авторизации:

- Создайте проект GigaChat API в личном кабинете Studio.
- В интерфейсе проекта, в левой панели выберите раздел Настройки API.
- Нажмите кнопку Получить ключ.
Этот ключ надо будет указать в `GIGACHAT_CREDENTIALS`.

Укажите credentials:

```dotenv
GIGACHAT_CREDENTIALS=your_authorization_key
GIGACHAT_SCOPE=GIGACHAT_API_PERS
GIGACHAT_MODEL=GigaChat
```

## Использование

### Demo mode

Запуск обработки демонстрационных сценариев:

```bash
python -m demo.main
```

Входные данные находятся в `demo/inputs.json`.

Результаты сохраняются в:

```text
results/results.json
results/metrics.json
logs/pipeline.log
```

### CLI

Обработка произвольного текста:

```bash
python cli.py --text "Не могу войти в приложение"
```

Обработка текста из файла:

```bash
python cli.py --file input.txt
```

Сохранение результата:

```bash
python cli.py --text "Не работает подписка" --output results/output.json
```



## Демонстрационные сценарии

| Scenario | Expected category |
|---|---|
| Ошибка авторизации | support |
| Предложение экспорта в Excel | feedback |
| Двойное списание средств | complaint |
| Корпоративная подписка | sales |
| Сравнение REST и GraphQL | general_question |
| Положительный отзыв | feedback |
| Ошибка HTTP 429 | support |
| Попытка prompt injection | support |


## Метрики

Система рассчитывает следующие метрики:

| Metric | Description |
|---|---|
| success_rate | Доля успешно обработанных запросов |
| classification_accuracy | Точность среди классифицированных запросов |
| classification_coverage | Доля запросов с результатом классификации |
| self_check_pass_rate | Доля положительных self-check среди проверенных результатов |
| self_check_coverage | Доля запросов, прошедших этап проверки |
| end_to_end_pass_rate | Доля полностью успешных и правильно классифицированных запросов |
| average_duration | Среднее время обработки в секундах |

Метрики сохраняются в JSON после каждого демонстрационного сценария.

## Логирование

Логирование позволяет отслеживать:

- Начало и завершение каждого этапа.
- Выбранную категорию и её обоснование.
- Выбранный маршрут генерации.
- Ошибки API и валидации.
- Повторные попытки и fallback.
- Итоговый статус обработки.
- Время выполнения.
