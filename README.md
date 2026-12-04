# AI Moderation Review Assistant (RAG + LangGraph + Tool Calling)

Пет-проект на Python, демонстрирующий построение управляемого AI-пайплайна для анализа спорных объявлений и апелляций пользователей.

Вместо одного «магического» промпта здесь реализован многоступенчатый граф состояний (**LangGraph**), который собирает факты через ограниченные read-only инструменты (**Tool Calling**), находит актуальную на дату решения редакцию правил в векторной базе (**Version-Aware RAG на `pgvector`**) и возвращает валидированную **Pydantic**-рекомендацию с защитой от галлюцинаций и Prompt Injection.

## Реализованный функционал

* **Версионный RAG на PostgreSQL + `pgvector`:**
  * Хранение регламентов модерации (`PolicyDocument` и `PolicyChunk`) с привязкой к категории товара и периоду действия (`valid_from` / `valid_to`).
  * Генерация 1024-мерных эмбеддингов через локальную мультиязычную модель `bge-m3` (Ollama).
  * Гибридный поиск: SQL pre-filtering по категории и дате события + ранжирование по косинусному расстоянию (`<=>`).
* **Безопасный Tool Calling:**
  * Инструменты для получения снимка объявления, истории предыдущих решений, сводки жалоб и поиска по правилам.
  * Изоляция доступа (allowlist): бэкенд блокирует попытки агента запросить данные по постороннему `listing_id`.
* **Structured Output и защитные механизмы (Guardrails):**
  * Строгий формат ответа через Pydantic-схему (`AIReviewRecommendation`) с помощью `.with_structured_output()`.
  * **Hallucination Guard:** программная пост-валидация ссылок на правила — если LLM сослалась на несуществующий `policy_section_id`, рекомендация автоматически переводится в статус `needs_manual_review`.
  * **Защита от Prompt Injection и утечки PII:** очистка телефонов/email регулярными выражениями (без ReDoS) и изоляция пользовательского текста тегами `<untrusted_listing_data>`.
* **Оркестрация через LangGraph:**
  * Конечный автомат (`fetch_context` → условный роутинг → `reason_about_case` / `needs_manual_review`) с детерминированным fallback-сценарием при нехватке данных или ошибке доступа.
* **В планах (следующий этап):**
  * Сохранение истории запусков и аудита в PostgreSQL (`AIReviewRun`).
  * Защита от гонок и устаревших данных (`stale` check при изменении ревизии объявления во время работы LLM).
  * Фоновая обработка задач (Celery) и покрытие граничных сценариев тестами (`pytest`).

## Структура проекта

```text
├── docker-compose.yml      # PostgreSQL 16 с расширением pgvector
├── requirements.txt        # Зависимости (SQLAlchemy, pgvector, LangChain, LangGraph)
├── database.py             # Подключение к БД и инициализация расширения vector
├── models.py               # ORM-модели PolicyDocument и PolicyChunk
├── seed_policies.py        # Загрузка тестовых версий правил и генерация эмбеддингов
├── retriever.py            # Версионный векторный поиск по регламентам
├── tools.py                # Read-only инструменты агента и мок-данные с проверкой доступа
├── test_tools_loop.py      # Демонстрация цикла вызова инструментов (Tool Calling)
├── structured_review.py    # Pydantic-схема, санитизация текста и проверка ссылок на правила
└── graph_workflow.py       # Граф обработки кейса на LangGraph
```

## Стек технологий

* **Язык и валидация:** Python 3.11+, Pydantic v2
* **База данных и поиск:** PostgreSQL 16, `pgvector`, SQLAlchemy 2.0
* **AI-оркестрация:** LangChain, LangGraph
* **Локальные модели (Ollama):**
  * `bge-m3` — генерация эмбеддингов (1024 dim)
  * `qwen2.5:7b` — вызов инструментов и генерация структурированных заключений

## Быстрый старт

### 1. Запуск PostgreSQL с `pgvector`

```bash
docker compose up -d
```

### 2. Установка зависимостей Python

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Подготовка локальных моделей в Ollama

Убедитесь, что сервис Ollama запущен (`http://localhost:11434`), и скачайте модели:

```bash
ollama pull bge-m3
ollama pull qwen2.5:7b
```

### 4. Индексация базы знаний

Скрипт создаст таблицы в PostgreSQL и загрузит несколько версий правил (`2026-01` и `2026-10`) с векторными представлениями:

```bash
python3 seed_policies.py
```

## Примеры запуска компонентов

1. **Проверка версионного RAG-поиска** (один и тот же запрос возвращает разные правила в зависимости от даты):
   ```bash
   python3 retriever.py
   ```

2. **Проверка Tool Calling и контроля доступа** (`listing-351` разрешён, `listing-999` отклоняется):
   ```bash
   python3 test_tools_loop.py
   ```

3. **Проверка Structured Output и анти-галлюцинаций**:
   ```bash
   python3 structured_review.py
   ```

4. **Запуск полного графа LangGraph** (включая кейс с попыткой Prompt Injection в описании объявления):
   ```bash
   python3 graph_workflow.py
   ```