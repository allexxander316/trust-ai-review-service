from datetime import datetime, timezone
from langchain_ollama import OllamaEmbeddings

from database import SessionLocal, init_db
from models import PolicyDocument, PolicyChunk

# Инициализируем клиент эмбеддингов через локальную Ollama
embeddings_client = OllamaEmbeddings(
    model="bge-m3",
    base_url="http://localhost:11434"
)


def seed_data():
    init_db()

    with SessionLocal() as session:
        # Очистим старые данные перед повторным запуском
        session.query(PolicyDocument).delete()
        session.commit()

        # 1. Создаем Документ №1: Старая редакция правил для "auto" (действовала в начале 2026)
        doc_auto_old = PolicyDocument(
            policy_id="rules-auto",
            policy_version="2026-01",
            category="auto",
            valid_from=datetime(2026, 1, 1, tzinfo=timezone.utc),
            valid_to=datetime(2026, 9, 30, 23, 59, 59, tzinfo=timezone.utc),
            source_url="https://internal.avito.ru/policies/auto/2026-01"
        )

        # 2. Создаем Документ №2: Актуальная редакция для "auto" (действует с октября 2026)
        doc_auto_new = PolicyDocument(
            policy_id="rules-auto",
            policy_version="2026-10",
            category="auto",
            valid_from=datetime(2026, 10, 1, tzinfo=timezone.utc),
            valid_to=None,  # Действует по настоящее время
            source_url="https://internal.avito.ru/policies/auto/2026-10"
        )

        # 3. Создаем Документ №3: Правила для "electronics" (чтобы проверить фильтр по категориям)
        doc_electronics = PolicyDocument(
            policy_id="rules-electronics",
            policy_version="2026-10",
            category="electronics",
            valid_from=datetime(2026, 1, 1, tzinfo=timezone.utc),
            valid_to=None,
            source_url="https://internal.avito.ru/policies/electronics/2026-10"
        )

        session.add_all([doc_auto_old, doc_auto_new, doc_electronics])
        session.flush()  # Получаем ID документов до коммита

        # Набор пунктов правил (в реальности режется парсером по заголовкам Markdown)
        raw_chunks = [
            # Старое правило по авто (тогда документы не требовали в тексте)
            (doc_auto_old.id, "auto-doc-3.1",
             "Продажа автомобиля без ПТС разрешена, если продавец указал, что машина продается на запчасти."),

            # Новые правила по авто (с октября 2026 правила ужесточили)
            (doc_auto_new.id, "auto-doc-3.1",
             "Запрещена публикация объявлений о продаже автомобилей без регистрации, с проблемными документами или без ПТС (даже под видом разбора на запчасти)."),
            (doc_auto_new.id, "auto-category-4.2",
             "Запчасти, шины, диски и аксессуары должны размещаться строго в категории 'Запчасти и аксессуары'. Размещение отдельных деталей в категории 'Автомобили' запрещено."),
            (doc_auto_new.id, "auto-price-5.1",
             "В поле цены должна быть указана полная стоимость автомобиля при покупке за наличный расчет без учета скидок по кредиту и трейд-ин."),

            # Правило из электроники
            (doc_electronics.id, "elec-sim-1.1",
             "Запрещена продажа активированных SIM-карт и оборудования для негласного получения информации (скрытых камер, жучков).")
        ]

        print("Генерируем векторы через Ollama (bge-m3)...")
        texts_to_embed = [item[2] for item in raw_chunks]

        # За один вызов превращаем список из 5 текстов в список из 5 векторов по 1024 числа
        vectors = embeddings_client.embed_documents(texts_to_embed)

        for (doc_id, section_id, content), vector in zip(raw_chunks, vectors):
            chunk = PolicyChunk(
                document_id=doc_id,
                section_id=section_id,
                content=content,
                embedding=vector
            )
            session.add(chunk)

        session.commit()
        print(f"Успешно сохранено {len(raw_chunks)} пунктов правил с векторами!")


if __name__ == "__main__":
    seed_data()