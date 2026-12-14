
import json
import sys
from pathlib import Path

import faiss
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings
from database.connection import Database
from database.repositories.chunk_repository import ChunkRepository
from rag.embeddings import EmbeddingService
from rag.retrieval import RetrievalService
from rag.vector_index import VectorIndexService

DATASET_PATH = (
    PROJECT_ROOT / "tests" / "evaluation" / "rag_dataset.json"
)

K_VALUES = (1, 3, 5, 10)

# Número máximo de chunks examinados para encontrar páginas distintas.
CANDIDATE_CHUNKS = 100

# Caminhos dos dois ambientes de avaliação.
CONFIGURATIONS = {
    "BASELINE ORIGINAL": {
        "database": settings.data_dir / "cangaco_ai.sqlite3",
        "index": settings.data_dir / "faiss.index",
    },
    "EXPERIMENTO": {
        "database": (
            settings.data_dir
            / "evaluation"
            / "cangaco_ai_experimental.sqlite3"
        ),
        "index": (
            settings.data_dir
            / "evaluation"
            / "faiss_experimental.index"
        ),
    },
}


def load_dataset() -> dict:
    """Carrega o dataset de avaliação."""
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_document_names(db: Database) -> dict[str, str]:
    """Obtém a relação entre IDs e nomes dos documentos."""
    with db.connection() as connection:
        rows = connection.execute(
            "SELECT id, filename FROM documents"
        ).fetchall()

    return {
        row["id"]: row["filename"]
        for row in rows
    }


def create_retrieval_service(
    database_path: Path,
    index_path: Path,
    embedding_service: EmbeddingService,
) -> tuple[RetrievalService, dict[str, str]]:
    """Carrega um ambiente de recuperação sem reconstruir seu índice."""

    if not database_path.is_file():
        raise FileNotFoundError(
            f"Banco SQLite não encontrado: {database_path}"
        )

    if not index_path.is_file():
        raise FileNotFoundError(
            f"Índice FAISS não encontrado: {index_path}"
        )

    db = Database(db_path=database_path)
    chunk_repository = ChunkRepository(db=db)

    chunks = chunk_repository.list_all()

    if not chunks:
        raise RuntimeError(
            f"Nenhum chunk encontrado no banco: {database_path}"
        )

    chunk_ids = [chunk.id for chunk in chunks]

    if any(chunk_id is None for chunk_id in chunk_ids):
        raise RuntimeError(
            "Foram encontrados chunks sem ID no SQLite."
        )

    expected_ids = set(chunk_ids)

    if len(expected_ids) != len(chunk_ids):
        raise RuntimeError(
            "Existem IDs de chunks duplicados no SQLite."
        )

    document_names = load_document_names(db)

    for chunk in chunks:
        if chunk.document_id not in document_names:
            raise RuntimeError(
                f"Documento não encontrado para o chunk {chunk.id}."
            )

        if len(chunk.embedding) != 384:
            raise RuntimeError(
                f"Embedding do chunk {chunk.id} possui dimensão inválida."
            )

    # Carrega o FAISS diretamente, sem chamar load_or_rebuild().
    loaded_index = faiss.read_index(str(index_path))

    if not isinstance(loaded_index, faiss.IndexIDMap2):
        raise TypeError(
            f"O índice não é IndexIDMap2: {index_path}"
        )

    if loaded_index.d != 384:
        raise RuntimeError(
            f"Dimensão FAISS incompatível: {loaded_index.d}"
        )

    actual_ids = set(
        faiss.vector_to_array(
            loaded_index.id_map
        ).astype(np.int64).tolist()
    )

    if actual_ids != expected_ids:
        missing = expected_ids - actual_ids
        unexpected = actual_ids - expected_ids

        raise RuntimeError(
            "Inconsistência entre SQLite e FAISS. "
            f"Vetores ausentes: {len(missing)}; "
            f"IDs inesperados: {len(unexpected)}. "
            "Nenhum índice foi reconstruído."
        )

    vector_index = VectorIndexService(
        dimension=384,
        index_path=index_path,
    )

    # Injeta o índice validado diretamente, sem persistir alterações.
    vector_index._index = loaded_index

    retrieval_service = RetrievalService(
        embedding_service=embedding_service,
        vector_index=vector_index,
        chunk_repository=chunk_repository,
    )

    return retrieval_service, document_names


def retrieve_unique_pages(
    retrieval_service: RetrievalService,
    document_names: dict[str, str],
    question: str,
) -> list[dict]:
    """
    Recupera chunks e os converte em páginas distintas.

    A posição de cada página é determinada pela primeira ocorrência
    de um chunk pertencente a ela na lista de resultados do FAISS.
    """

    results = retrieval_service.retrieve(
        query=question,
        top_k=CANDIDATE_CHUNKS,
    )

    unique_pages = []
    seen_pages = set()

    for result in results:
        chunk = result.chunk

        filename = document_names[chunk.document_id]
        page_number = chunk.page_number

        page_key = (filename, page_number)

        if page_key in seen_pages:
            continue

        seen_pages.add(page_key)

        unique_pages.append({
            "filename": filename,
            "page": page_number,
            "score": result.score,
            "chunk_id": chunk.id,
        })

    return unique_pages

def inspect_raw_chunks(
    retrieval_service: RetrievalService,
    document_names: dict[str, str],
    question: str,
    target_filename: str,
    target_page: int,
) -> None:
    """
    Inspeciona os chunks brutos recuperados para uma pergunta.

    Exibe os 30 primeiros resultados e verifica se a página-alvo
    aparece entre os 100 candidatos recuperados.
    """

    results = retrieval_service.retrieve(
        query=question,
        top_k=CANDIDATE_CHUNKS,
    )

    print("\n=== INSPEÇÃO DOS CHUNKS BRUTOS ===")
    print(f"Pergunta: {question}")
    print(f"Total de candidatos: {len(results)}")

    print("\nPrimeiros 30 chunks recuperados:")

    for rank, result in enumerate(results[:30], start=1):
        chunk = result.chunk
        filename = document_names[chunk.document_id]

        print(
            f"\n{rank:>2}. "
            f"ID={chunk.id} | "
            f"Documento={filename} | "
            f"Página={chunk.page_number} | "
            f"Score={result.score:.4f}"
        )

        print(f"Texto: {chunk.text[:500]!r}")

    target_results = [
        (rank, result)
        for rank, result in enumerate(results, start=1)
        if (
            document_names[result.chunk.document_id] == target_filename
            and result.chunk.page_number == target_page
        )
    ]

    print("\nChunks da página relevante:")

    if not target_results:
        print(
            f"Nenhum chunk de {target_filename}, "
            f"página {target_page}, apareceu entre os "
            f"{len(results)} candidatos."
        )
        return

    for rank, result in target_results:
        print(
            f"\nRank={rank} | "
            f"ID={result.chunk.id} | "
            f"Score={result.score:.4f}"
        )

        print(f"Texto: {result.chunk.text!r}")

def get_relevant_pages(question: dict) -> set[tuple[str, int]]:
    """Obtém as páginas relevantes definidas no dataset."""

    return {
        (reference["filename"], reference["page"])
        for reference in question["references"]
    }


def calculate_metrics(
    retrieved_pages: list[dict],
    relevant_pages: set[tuple[str, int]],
    k: int,
) -> dict:
    """Calcula Recall@K, Precision@K e MRR@K por página."""

    top_k = retrieved_pages[:k]

    relevant_retrieved = [
        page
        for page in top_k
        if (page["filename"], page["page"]) in relevant_pages
    ]

    recall = (
        len(relevant_retrieved) / len(relevant_pages)
        if relevant_pages
        else 0.0
    )

    precision = len(relevant_retrieved) / k

    reciprocal_rank = next(
        (
            1 / rank
            for rank, page in enumerate(top_k, start=1)
            if (page["filename"], page["page"]) in relevant_pages
        ),
        0.0,
    )

    return {
        "recall": recall,
        "precision": precision,
        "reciprocal_rank": reciprocal_rank,
    }


def evaluate_answerable(
    retrieval_service: RetrievalService,
    document_names: dict[str, str],
    questions: list[dict],
) -> list[dict]:
    """Avalia as perguntas que possuem respostas na documentação."""

    evaluations = []

    for question in questions:
        retrieved_pages = retrieve_unique_pages(
            retrieval_service=retrieval_service,
            document_names=document_names,
            question=question["question"],
        )

        relevant_pages = get_relevant_pages(question)

        metrics = {
            k: calculate_metrics(
                retrieved_pages,
                relevant_pages,
                k,
            )
            for k in K_VALUES
        }

        evaluations.append({
            "id": question["id"],
            "question": question["question"],
            "retrieved_pages": retrieved_pages,
            "relevant_pages": relevant_pages,
            "metrics": metrics,
        })

    return evaluations


def evaluate_no_answer(
    retrieval_service: RetrievalService,
    document_names: dict[str, str],
    questions: list[dict],
) -> list[dict]:
    """
    Examina as páginas recuperadas para perguntas sem resposta documental.

    Não interpreta a similaridade como evidência de alucinação.
    """

    evaluations = []

    for question in questions:
        retrieved_pages = retrieve_unique_pages(
            retrieval_service=retrieval_service,
            document_names=document_names,
            question=question["question"],
        )

        evaluations.append({
            "id": question["id"],
            "question": question["question"],
            "expected_behavior": question["expected_behavior"],
            "retrieved_pages": retrieved_pages[:10],
        })

    return evaluations


def aggregate_results(evaluations: list[dict]) -> dict:
    """Calcula a média macro das métricas por pergunta."""

    if not evaluations:
        raise ValueError("Não existem avaliações para agregar.")

    aggregated = {}

    for k in K_VALUES:
        aggregated[k] = {}

        for metric in (
            "recall",
            "precision",
            "reciprocal_rank",
        ):
            values = [
                evaluation["metrics"][k][metric]
                for evaluation in evaluations
            ]

            aggregated[k][metric] = (
                sum(values) / len(values)
            )

    return aggregated


def print_metrics(title: str, aggregated: dict) -> None:
    """Apresenta as métricas agregadas."""

    print(f"\n=== {title} ===")

    print(
        f"{'Métrica':<18}"
        f"{'@1':>10}"
        f"{'@3':>10}"
        f"{'@5':>10}"
        f"{'@10':>10}"
    )

    metric_names = {
        "recall": "Recall",
        "precision": "Precision",
        "reciprocal_rank": "MRR",
    }

    for metric, label in metric_names.items():
        values = [
            aggregated[k][metric]
            for k in K_VALUES
        ]

        print(
            f"{label:<18}"
            + "".join(
                f"{value:>10.4f}"
                for value in values
            )
        )


def print_answerable_details(evaluations: list[dict]) -> None:
    """Apresenta resultados individuais das perguntas respondíveis."""

    print("\n=== RESULTADOS INDIVIDUAIS ===")

    for evaluation in evaluations:
        print(f"\n[{evaluation['id']}] {evaluation['question']}")

        for k in K_VALUES:
            metrics = evaluation["metrics"][k]

            print(
                f"  K={k:<2} "
                f"Recall={metrics['recall']:.4f} | "
                f"Precision={metrics['precision']:.4f} | "
                f"MRR={metrics['reciprocal_rank']:.4f}"
            )

        print("  Páginas relevantes:")

        for filename, page in sorted(evaluation["relevant_pages"]):
            print(f"    - {filename}, página {page}")

        print("  Primeiras páginas recuperadas:")

        for rank, result in enumerate(
            evaluation["retrieved_pages"][:10],
            start=1,
        ):
            print(
                f"    {rank:>2}. "
                f"{result['filename']} | "
                f"página {result['page']} | "
                f"score={result['score']:.4f}"
            )


def print_no_answer_details(evaluations: list[dict]) -> None:
    """Apresenta os resultados das perguntas sem resposta documental."""

    print("\n=== PERGUNTAS SEM RESPOSTA DOCUMENTAL ===")

    for evaluation in evaluations:
        print(
            f"\n[{evaluation['id']}] "
            f"{evaluation['question']}"
        )

        print(
            f"  Comportamento esperado: "
            f"{evaluation['expected_behavior']}"
        )

        print("  Páginas recuperadas:")

        for rank, result in enumerate(
            evaluation["retrieved_pages"],
            start=1,
        ):
            print(
                f"    {rank:>2}. "
                f"{result['filename']} | "
                f"página {result['page']} | "
                f"score={result['score']:.4f}"
            )

def compare_query_variants(
    retrieval_service: RetrievalService,
    document_names: dict[str, str],
    target_filename: str,
    target_page: int,
) -> None:
    """Compara formulações de consulta para a mesma informação."""

    queries = {
        "Português original": (
            "Quais interfaces digitais o BME280 suporta?"
        ),
        "Português simplificado": (
            "Como o BME280 se comunica com outros dispositivos?"
        ),
        "Português técnico": (
            "Quais protocolos de comunicação digital são suportados pelo sensor BME280?"
        ),
        "Inglês técnico": (
            "Which digital communication interfaces are supported by the BME280 sensor?"
        ),
        "Terminologia do datasheet": (
            "BME280 I2C SPI digital interfaces"
        ),
    }

    print("\n=== COMPARAÇÃO DE FORMULAÇÕES DA CONSULTA ===")

    for label, query in queries.items():
        results = retrieval_service.retrieve(
            query=query,
            top_k=CANDIDATE_CHUNKS,
        )

        target = next(
            (
                (rank, result)
                for rank, result in enumerate(results, start=1)
                if (
                    document_names[result.chunk.document_id]
                    == target_filename
                    and result.chunk.page_number == target_page
                )
            ),
            None,
        )

        if target is None:
            print(f"\n{label}: não encontrado entre 100 candidatos.")
            continue

        rank, result = target

        print(
            f"\n{label}: "
            f"rank={rank} | "
            f"score={result.score:.4f} | "
            f"chunk_id={result.chunk.id}"
        )

def main() -> None:
    """Executa a avaliação comparativa dos dois índices."""

    dataset = load_dataset()

    embedding_service = EmbeddingService(
        model_name="intfloat/multilingual-e5-small",
        batch_size=4,
    )

    all_results = {}

    for name, paths in CONFIGURATIONS.items():
        print("\n" + "=" * 70)
        print(f"AVALIAÇÃO: {name}")
        print("=" * 70)

        retrieval_service, document_names = create_retrieval_service(
            database_path=paths["database"],
            index_path=paths["index"],
            embedding_service=embedding_service,
        )

        if name == "EXPERIMENTO":
            inspect_raw_chunks(
                retrieval_service=retrieval_service,
                document_names=document_names,
                question=(
                    "Quais interfaces digitais o BME280 suporta?"
                ),
                target_filename="bme280_datasheet.pdf",
                target_page=2,
            )

            compare_query_variants(
                retrieval_service=retrieval_service,
                document_names=document_names,
                target_filename="bme280_datasheet.pdf",
                target_page=2,
            )

        answerable = evaluate_answerable(
            retrieval_service=retrieval_service,
            document_names=document_names,
            questions=dataset["answerable"],
        )

        no_answer = evaluate_no_answer(
            retrieval_service=retrieval_service,
            document_names=document_names,
            questions=dataset["no_answer"],
        )

        aggregated = aggregate_results(answerable)

        print_metrics(
            title=f"MÉTRICAS AGREGADAS — {name}",
            aggregated=aggregated,
        )

        print_answerable_details(answerable)
        print_no_answer_details(no_answer)

        all_results[name] = {
            "aggregated": aggregated,
            "answerable": answerable,
            "no_answer": no_answer,
        }

    print("\n" + "=" * 70)
    print("COMPARAÇÃO FINAL")
    print("=" * 70)

    for name, results in all_results.items():
        print_metrics(
            title=name,
            aggregated=results["aggregated"],
        )


if __name__ == "__main__":
    main()
