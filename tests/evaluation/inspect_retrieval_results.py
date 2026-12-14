
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.services import get_document_service
from rag.retrieval import RetrievalService

DATASET_PATH = PROJECT_ROOT / "tests" / "evaluation" / "rag_dataset.json"


def main():
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    document_service = get_document_service()
    document_service.initialize_index()

    retrieval_service = RetrievalService(
        embedding_service=document_service.embedding_service,
        vector_index=document_service.vector_index,
        chunk_repository=document_service.chunk_repository,
    )

    for question in dataset["answerable"]:
        print("\n" + "=" * 90)
        print(f"[{question['id']}] {question['question']}")
        print(f"Referências: {question['references']}")

        results = retrieval_service.retrieve(
            query=question["question"],
            top_k=5,
        )

        for rank, result in enumerate(results, start=1):
            chunk = result.chunk

            print("\n" + "-" * 70)
            print(
                f"Rank: {rank} | "
                f"Chunk ID: {chunk.id} | "
                f"Document ID: {chunk.document_id} | "
                f"Página: {chunk.page_number} | "
                f"Score: {result.score:.4f}"
            )
            print(chunk.text[:1000])


if __name__ == "__main__":
    main()
