
from uuid import uuid4

from database.connection import Database, database
from database.models import ChunkRecord, DocumentRecord
from database.repositories.chunk_repository import ChunkRepository


class DocumentPersistenceService:
    """Persiste documentos e seus chunks atomicamente no SQLite."""

    def __init__(self, db: Database = database) -> None:
        self.db = db

    def save_document(
        self,
        filename: str,
        file_hash: str,
        file_size: int,
        page_count: int,
        chunks: list[ChunkRecord],
    ) -> tuple[DocumentRecord, list[int]]:
        """Insere documento e chunks em uma única transação."""

        if not filename.strip():
            raise ValueError("O nome do arquivo não pode estar vazio.")

        if not file_hash.strip():
            raise ValueError("O hash do arquivo não pode estar vazio.")

        if file_size <= 0:
            raise ValueError("O tamanho do arquivo deve ser positivo.")

        if page_count <= 0:
            raise ValueError("O número de páginas deve ser positivo.")

        if not chunks:
            raise ValueError("O documento precisa possuir chunks.")

        if any(chunk.document_id for chunk in chunks):
            raise ValueError(
                "Os chunks não devem possuir um document_id previamente definido."
            )

        document_id = str(uuid4())

        prepared_chunks = []

        for chunk in chunks:
            if not chunk.text.strip():
                raise ValueError("O texto dos chunks não pode estar vazio.")

            if chunk.page_number <= 0 or chunk.chunk_index < 0:
                raise ValueError("Metadados do chunk inválidos.")

            if chunk.embedding_dimension != len(chunk.embedding):
                raise ValueError("Dimensão do embedding incompatível.")

            embedding = ChunkRepository._serialize_embedding(
                chunk.embedding
            )

            prepared_chunks.append((chunk, embedding))

        inserted_ids = []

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

            for chunk, embedding in prepared_chunks:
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
                        document_id,
                        chunk.page_number,
                        chunk.chunk_index,
                        chunk.text,
                        embedding,
                        chunk.embedding_dimension,
                    ),
                )

                inserted_ids.append(cursor.lastrowid)

            row = connection.execute(
                "SELECT * FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()

        return DocumentRecord(**dict(row)), inserted_ids
