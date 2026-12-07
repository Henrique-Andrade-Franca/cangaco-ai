
from uuid import uuid4

from database.connection import Database, database
from database.models import DocumentRecord


class DocumentRepository:
    """Gerencia a persistência dos documentos."""

    def __init__(self, db: Database = database) -> None:
        self.db = db

    def create(
        self,
        filename: str,
        file_hash: str,
        file_size: int,
        page_count: int = 0,
    ) -> DocumentRecord:
        if not filename.strip():
            raise ValueError("O nome do arquivo não pode estar vazio.")

        if not file_hash.strip():
            raise ValueError("O hash do arquivo não pode estar vazio.")

        if file_size <= 0:
            raise ValueError("O tamanho do arquivo deve ser positivo.")

        if page_count < 0:
            raise ValueError("O número de páginas não pode ser negativo.")

        document_id = str(uuid4())

        with self.db.connection() as connection:
            connection.execute(
                """
                INSERT INTO documents (
                    id, filename, file_hash, file_size, page_count
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    filename,
                    file_hash,
                    file_size,
                    page_count,
                ),
            )

            row = connection.execute(
                "SELECT * FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()

        return DocumentRecord(**dict(row))

    def get_by_id(self, document_id: str) -> DocumentRecord | None:
        with self.db.connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()

        return DocumentRecord(**dict(row)) if row else None

    def get_by_hash(self, file_hash: str) -> DocumentRecord | None:
        with self.db.connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE file_hash = ?",
                (file_hash,),
            ).fetchone()

        return DocumentRecord(**dict(row)) if row else None

    def list_all(self) -> list[DocumentRecord]:
        with self.db.connection() as connection:
            rows = connection.execute(
                "SELECT * FROM documents ORDER BY created_at DESC, id"
            ).fetchall()

        return [DocumentRecord(**dict(row)) for row in rows]

    def delete(self, document_id: str) -> bool:
        with self.db.connection() as connection:
            cursor = connection.execute(
                "DELETE FROM documents WHERE id = ?",
                (document_id,),
            )

        return cursor.rowcount > 0
