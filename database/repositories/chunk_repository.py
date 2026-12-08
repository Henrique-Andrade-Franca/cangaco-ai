
import math
import struct

from database.connection import Database, database
from database.models import ChunkRecord


class ChunkRepository:
    """Gerencia chunks e seus embeddings."""

    def __init__(self, db: Database = database) -> None:
        self.db = db

    @staticmethod
    def _serialize_embedding(embedding: list[float]) -> bytes:
        if not embedding:
            raise ValueError("O embedding não pode estar vazio.")

        if not all(math.isfinite(value) for value in embedding):
            raise ValueError("O embedding contém valores não finitos.")

        return struct.pack(
            f"<{len(embedding)}f",
            *embedding,
        )

    @staticmethod
    def _deserialize_embedding(
        data: bytes,
        dimension: int,
    ) -> list[float]:
        expected_size = dimension * 4

        if dimension <= 0 or len(data) != expected_size:
            raise ValueError("Dados do embedding possuem dimensão inválida.")

        return list(struct.unpack(f"<{dimension}f", data))

    def add_many(self, chunks: list[ChunkRecord]) -> list[int]:
        if not chunks:
            raise ValueError("A lista de chunks não pode estar vazia.")

        document_ids = {chunk.document_id for chunk in chunks}

        if len(document_ids) != 1:
            raise ValueError(
                "Todos os chunks devem pertencer ao mesmo documento."
            )

        embeddings = []

        for chunk in chunks:
            if not chunk.text.strip():
                raise ValueError("O texto dos chunks não pode estar vazio.")

            if chunk.page_number <= 0 or chunk.chunk_index < 0:
                raise ValueError("Metadados do chunk inválidos.")

            if chunk.embedding_dimension != len(chunk.embedding):
                raise ValueError("Dimensão do embedding incompatível.")

            embeddings.append(
                self._serialize_embedding(chunk.embedding)
            )

        inserted_ids = []

        with self.db.connection() as connection:
            for chunk, embedding in zip(
                    chunks,
                    embeddings,
                    strict=True,
            ):
                cursor = connection.execute(
                    """
                    INSERT INTO chunks (
                        document_id,
                        page_number,
                        chunk_index,
                        text,
                        embedding,
                        embedding_dimension
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.document_id,
                        chunk.page_number,
                        chunk.chunk_index,
                        chunk.text,
                        embedding,
                        chunk.embedding_dimension,
                    ),
                )

                inserted_ids.append(cursor.lastrowid)

        return inserted_ids

    def get_by_document(
        self,
        document_id: str,
    ) -> list[ChunkRecord]:
        with self.db.connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM chunks
                WHERE document_id = ?
                ORDER BY page_number, chunk_index
                """,
                (document_id,),
            ).fetchall()

        return [
            ChunkRecord(
                id=row["id"],
                document_id=row["document_id"],
                page_number=row["page_number"],
                chunk_index=row["chunk_index"],
                text=row["text"],
                embedding=self._deserialize_embedding(
                    row["embedding"],
                    row["embedding_dimension"],
                ),
                embedding_dimension=row["embedding_dimension"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def get_by_ids(self, chunk_ids: list[int]) -> list[ChunkRecord]:
        """Recupera chunks pelos IDs informados."""
        if not chunk_ids:
            return []

        placeholders = ", ".join("?" for _ in chunk_ids)

        with self.db.connection() as connection:
            rows = connection.execute(
                f"""
                SELECT * FROM chunks
                WHERE id IN ({placeholders})
                """,
                chunk_ids,
            ).fetchall()

        return [
            ChunkRecord(
                id=row["id"],
                document_id=row["document_id"],
                page_number=row["page_number"],
                chunk_index=row["chunk_index"],
                text=row["text"],
                embedding=self._deserialize_embedding(
                    row["embedding"],
                    row["embedding_dimension"],
                ),
                embedding_dimension=row["embedding_dimension"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def list_all(self) -> list[ChunkRecord]:
        with self.db.connection() as connection:
            rows = connection.execute(
                "SELECT * FROM chunks ORDER BY id"
            ).fetchall()

        return [
            ChunkRecord(
                id=row["id"],
                document_id=row["document_id"],
                page_number=row["page_number"],
                chunk_index=row["chunk_index"],
                text=row["text"],
                embedding=self._deserialize_embedding(
                    row["embedding"],
                    row["embedding_dimension"],
                ),
                embedding_dimension=row["embedding_dimension"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def delete_by_document(self, document_id: str) -> int:
        with self.db.connection() as connection:
            cursor = connection.execute(
                "DELETE FROM chunks WHERE document_id = ?",
                (document_id,),
            )

        return cursor.rowcount
