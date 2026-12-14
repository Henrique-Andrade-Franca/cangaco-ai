
from config.settings import settings
from database.connection import Database
from database.document_persistence import DocumentPersistenceService
from database.repositories.chunk_repository import ChunkRepository
from database.repositories.document_repository import DocumentRepository
from documents.document_service import DocumentService
from rag.embeddings import EmbeddingService
from rag.vector_index import VectorIndexService


def main() -> None:
    evaluation_dir = settings.data_dir / "evaluation"

    db_path = evaluation_dir / "cangaco_ai_experimental.sqlite3"
    index_path = evaluation_dir / "faiss_experimental.index"

    pdf_files = sorted(settings.data_dir.glob("*.pdf"))

    if len(pdf_files) != 8:
        raise RuntimeError(
            f"Esperados 8 PDFs na pasta data; encontrados: {len(pdf_files)}."
        )

    if db_path.exists() or index_path.exists():
        raise RuntimeError(
            "A base ou o índice experimental já existem. "
            "Nenhum arquivo foi sobrescrito."
        )

    evaluation_dir.mkdir(parents=True, exist_ok=True)

    experimental_db = Database(db_path=db_path)
    experimental_db.initialize()

    document_repository = DocumentRepository(db=experimental_db)
    chunk_repository = ChunkRepository(db=experimental_db)
    persistence_service = DocumentPersistenceService(db=experimental_db)

    embedding_service = EmbeddingService(
        model_name="intfloat/multilingual-e5-small",
        batch_size=4,
    )

    vector_index = VectorIndexService(
        dimension=384,
        index_path=index_path,
    )

    document_service = DocumentService(
        embedding_service=embedding_service,
        vector_index=vector_index,
        document_repository=document_repository,
        chunk_repository=chunk_repository,
        persistence_service=persistence_service,
        chunk_size=1000,
        chunk_overlap=150,
    )

    print("\n=== REINDEXAÇÃO EXPERIMENTAL ===")
    print(f"Base SQLite: {db_path}")
    print(f"Índice FAISS: {index_path}")
    print(f"Documentos: {len(pdf_files)}\n")

    for position, pdf_path in enumerate(pdf_files, start=1):
        print(f"[{position}/8] Processando: {pdf_path.name}")
        document_service.ingest(pdf_path)

    with experimental_db.connection() as connection:
        document_count = connection.execute(
            "SELECT COUNT(*) FROM documents"
        ).fetchone()[0]

        chunk_count = connection.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]

    print("\n=== RESULTADO ===")
    print(f"Documentos indexados: {document_count}")
    print(f"Chunks gerados: {chunk_count}")
    print("Reindexação experimental concluída.")


if __name__ == "__main__":
    main()
