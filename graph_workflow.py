from datetime import datetime, timezone
from typing import TypedDict, Optional

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

from tools import (
    get_listing_snapshot,
    get_moderation_history,
    get_complaint_summary,
    search_policy,
)


class AgentState(TypedDict):
    # Входные параметры кейса
    case_id: str
    listing_id: str
    revision: int
    decision_date_iso: str

    # Собранные данные
    snapshot: Optional[dict]
    history: Optional[list | dict]
    complaints: Optional[dict]
    policies: Optional[list[dict]]

    # Флаг валидации и итоговый текст
    context_valid: bool
    result_text: Optional[str]


llm = ChatOllama(
    model="qwen2.5:7b",
    base_url="http://localhost:11434",
    temperature=0,
)


def fetch_context(state: AgentState) -> dict:
    """Узел сбора контекста: получаем факты по кейсу и релевантные правила."""
    snapshot = get_listing_snapshot.invoke({
        "listing_id": state["listing_id"],
        "revision": state["revision"],
    })
    history = get_moderation_history.invoke({
        "listing_id": state["listing_id"],
    })
    complaints = get_complaint_summary.invoke({
        "listing_id": state["listing_id"],
    })

    # Если снимок не получен или вернул ошибку — дальше идти бессмысленно
    if not snapshot or "error" in snapshot:
        return {
            "snapshot": snapshot,
            "history": history,
            "complaints": complaints,
            "policies": [],
            "context_valid": False,
        }

    category = snapshot.get("category", "auto")
    query = f"{snapshot.get('title', '')} {snapshot.get('description', '')}".strip()

    policies = search_policy.invoke({
        "query": query,
        "category": category,
        "decision_date_iso": state["decision_date_iso"],
    })

    return {
        "snapshot": snapshot,
        "history": history,
        "complaints": complaints,
        "policies": policies,
        "context_valid": bool(policies),
    }


def route_after_validation(state: AgentState) -> str:
    """Условный переход: решаем, куда отправить кейс дальше."""
    if state.get("context_valid"):
        return "reason_about_case"
    return "needs_manual_review"


def reason_about_case(state: AgentState) -> dict:
    """Узел анализа: LLM сопоставляет факты с найденными пунктами правил."""
    prompt = f"""
Кейс: {state["case_id"]}
Снимок объявления: {state["snapshot"]}
История модерации: {state["history"]}
Жалобы: {state["complaints"]}
Применимые правила: {state["policies"]}

Сформируй краткую аналитическую справку для модератора:
1. Что продается и какие есть сигналы/жалобы.
2. Какие пункты правил применимы и почему.
3. Предварительная рекомендация (подтвердить блокировку / отменить / требуется ручной разбор).
"""
    response = llm.invoke([
        SystemMessage(content="Ты ассистент модератора. Опирайся только на переданные данные и правила."),
        HumanMessage(content=prompt),
    ])
    return {"result_text": response.content}


def needs_manual_review(state: AgentState) -> dict:
    """Fallback-ветка при нехватке контекста или ошибке доступа."""
    reason = "Не удалось получить корректный снимок объявления или релевантные правила."
    if isinstance(state.get("snapshot"), dict) and "error" in state["snapshot"]:
        reason = f"Ошибка доступа/получения снимка: {state['snapshot']['error']}"

    return {
        "result_text": (
            f"[MANUAL_REVIEW_REQUIRED] Кейс {state['case_id']} направлен на ручной разбор. "
            f"Причина: {reason}"
        )
    }


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("fetch_context", fetch_context)
    graph.add_node("reason_about_case", reason_about_case)
    graph.add_node("needs_manual_review", needs_manual_review)

    graph.add_edge(START, "fetch_context")
    graph.add_conditional_edges(
        "fetch_context",
        route_after_validation,
        {
            "reason_about_case": "reason_about_case",
            "needs_manual_review": "needs_manual_review",
        },
    )
    graph.add_edge("reason_about_case", END)
    graph.add_edge("needs_manual_review", END)

    return graph.compile()


if __name__ == "__main__":
    app = build_graph()

    print("=== СЦЕНАРИЙ 1: Нормальный кейс (listing-351) ===")
    res_ok = app.invoke({
        "case_id": "case-101",
        "listing_id": "listing-351",
        "revision": 3,
        "decision_date_iso": "2026-10-10",
        "snapshot": None,
        "history": None,
        "complaints": None,
        "policies": None,
        "context_valid": False,
        "result_text": None,
    })
    print(res_ok["result_text"])

    print("\n=== СЦЕНАРИЙ 2: Ошибка доступа (listing-999) -> уходим в fallback ===")
    res_err = app.invoke({
        "case_id": "case-102",
        "listing_id": "listing-999",
        "revision": 1,
        "decision_date_iso": "2026-10-10",
        "snapshot": None,
        "history": None,
        "complaints": None,
        "policies": None,
        "context_valid": False,
        "result_text": None,
    })
    print(res_err["result_text"])