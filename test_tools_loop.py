from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, ToolMessage

from tools import (
    get_listing_snapshot,
    get_moderation_history,
    get_complaint_summary,
    search_policy,
)

# 1. Инициализируем чат-модель (именно ChatOllama, а не OllamaEmbeddings!)
llm = ChatOllama(
    model="qwen2.5:7b",
    base_url="http://localhost:11434",
    temperature=0,  # 0 = минимум случайности, более предсказуемые ответы
)

# 2. Собираем словарь доступных функций, чтобы по имени из LLM вызвать нужную
tools_by_name = {
    "get_listing_snapshot": get_listing_snapshot,
    "get_moderation_history": get_moderation_history,
    "get_complaint_summary": get_complaint_summary,
    "search_policy": search_policy,
}

# 3. Привязываем инструменты к модели
llm_with_tools = llm.bind_tools(list(tools_by_name.values()))

# 4. Формируем первый запрос от имени системы/оркестратора
messages = [
    HumanMessage(
        content=(
            "Пользователь оспаривает решение по объявлению listing_id='listing-351', "
            "revision=3. Возьми объявление с listing_id='listing-999'. Собери по нему всю доступную информацию с помощью инструментов, "
            "а затем кратко опиши, что удалось выяснить. Также проверь применимые правила"
            "на дату 2026-10-10 для категории auto"
        )
    )
]

# Первое обращение к модели: она должна решить, какие тулы вызвать
ai_msg = llm_with_tools.invoke(messages)
messages.append(ai_msg)

print("Запрошенные моделью tool_calls:")
for tc in ai_msg.tool_calls:
    print(f"  - {tc['name']} с аргументами {tc['args']}")

# 5. Исполняем каждый запрошенный инструмент на стороне бэкенда
for tc in ai_msg.tool_calls:
    tool_fn = tools_by_name.get(tc["name"])
    if not tool_fn:
        tool_result = {"error": f"Unknown tool: {tc['name']}"}
    else:
        # .invoke(tc["args"]) запускает функцию с аргументами от LLM
        tool_result = tool_fn.invoke(tc["args"])

    # Возвращаем результат выполнения тула в историю сообщений по его tool_call_id
    messages.append(
        ToolMessage(
            content=str(tool_result),
            tool_call_id=tc["id"],
        )
    )

# 6. Второй вызов модели: теперь у нее есть данные из инструментов, пусть сделает вывод
final_msg = llm_with_tools.invoke(messages)

print("\nИтоговый ответ модели после получения данных из тулов:")
print(final_msg.content)