from datetime import datetime, timezone
from sqlalchemy import select, or_
from langchain_ollama import OllamaEmbeddings

from database import SessionLocal
from models import PolicyDocument, PolicyChunk

embeddings_client = OllamaEmbeddings(
    model="bge-m3",
    base_url="http://localhost:11434"
)


def search_policies(
    query: str,
    category: str,
    decision_date: datetime,
    top_k: int = 2,
    max_distance: float = 0.65
) -> list[dict]:
    """
    Ищет релевантные пункты правил по смыслу с учетом категории и даты решения.
    """
    # 1. Превращаем поисковый запрос в вектор (1024 числа)
    query_vector = embeddings_client.embed_query(query)

    # Вычисляем косинусное расстояние (оператор <=> в pgvector)
    distance_expr = PolicyChunk.embedding.cosine_distance(query_vector)

    with SessionLocal() as session:
        # 2. Строим SQL-запрос: JOIN шапки документа + фильтрация + сортировка по вектору
        stmt = (
            select(
                PolicyChunk.section_id,
                PolicyChunk.content,
                PolicyDocument.policy_version,
                PolicyDocument.source_url,
                distance_expr.label("distance")
            )
            .join(PolicyDocument, PolicyChunk.document_id == PolicyDocument.id)
            .where(
                PolicyDocument.category == category,
                PolicyDocument.valid_from <= decision_date,
                or_(
                    PolicyDocument.valid_to.is_(None),
                    PolicyDocument.valid_to >= decision_date
                ),
                # Отсекаем совсем непохожие результаты по порогу расстояния
                distance_expr <= max_distance
            )
            .order_by(distance_expr.asc())
            .limit(top_k)
        )

        rows = session.execute(stmt).all()

        return [
            {
                "section_id": row.section_id,
                "policy_version": row.policy_version,
                "content": row.content,
                "source_url": row.source_url,
                "distance": round(float(row.distance), 4)
            }
            for row in rows
        ]


if __name__ == "__main__":
    print("=== ТЕСТ 1: Поиск по смыслу (слова не совпадают с текстом правила) ===")
    # В правиле написано: "Запчасти, шины, диски...", а мы ищем "комплект зимних колес"
    res1 = search_policies(
        query="продают комплект зимних колес R17 в разделе автомобилей",
        category="auto",
        decision_date=datetime(2026, 10, 15, tzinfo=timezone.utc)
    )
    for r in res1:
        print(r)

    print("\n=== ТЕСТ 2: Машина без ПТС в МАРТЕ 2026 (старая редакция правил) ===")
    res2 = search_policies(
        query="машина без документов, продаю целиком на разбор",
        category="auto",
        decision_date=datetime(2026, 3, 10, tzinfo=timezone.utc)
    )
    for r in res2:
        print(r)

    print("\n=== ТЕСТ 3: Та же машина без ПТС в ОКТЯБРЕ 2026 (новая редакция правил) ===")
    res3 = search_policies(
        query="машина без документов, продаю целиком на разбор",
        category="auto",
        decision_date=datetime(2026, 10, 15, tzinfo=timezone.utc)
    )
    for r in res3:
        print(r)