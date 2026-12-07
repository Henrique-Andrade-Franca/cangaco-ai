
from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentRecord:
    """Representa um documento armazenado."""

    id: str
    filename: str
    file_hash: str
    file_size: int
    page_count: int
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ChunkRecord:
    """Representa um trecho documental e seu embedding."""

    id: int | None
    document_id: str
    page_number: int
    chunk_index: int
    text: str
    embedding: list[float]
    embedding_dimension: int
    created_at: str | None = None
