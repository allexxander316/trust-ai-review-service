from datetime import datetime
from typing import Optional
from sqlalchemy import String, Text, DateTime, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship
from pgvector.sqlalchemy import Vector

from database import Base

# Размерность вектора (768 для локальных моделей типа nomic-embed-text / e5-base)
EMBEDDING_DIM = 1024


class PolicyDocument(Base):
    __tablename__ = "policy_documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    policy_id: Mapped[str] = mapped_column(String(100), index=True)  # например: "rules-auto"
    policy_version: Mapped[str] = mapped_column(String(50), index=True)  # например: "2026-10"
    category: Mapped[str] = mapped_column(String(50), index=True)  # например: "auto"
    valid_from: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    valid_to: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    source_url: Mapped[str] = mapped_column(String(255))

    # Связь с кусками текста (чанками)
    chunks: Mapped[list["PolicyChunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class PolicyChunk(Base):
    __tablename__ = "policy_chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("policy_documents.id", ondelete="CASCADE"))
    section_id: Mapped[str] = mapped_column(String(100), index=True)  # например: "auto-4.2"
    content: Mapped[str] = mapped_column(Text)  # сам текст пункта правил

    # Вот она — векторная колонка в SQLAlchemy:
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))

    document: Mapped["PolicyDocument"] = relationship(back_populates="chunks")