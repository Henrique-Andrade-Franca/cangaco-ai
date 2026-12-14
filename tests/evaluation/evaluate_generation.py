
import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.llm_service import LLMService
from ai.providers.gemini_provider import GeminiProvider
from config.settings import settings
from database.connection import Database
from database.repositories.chunk_repository import ChunkRepository
from database.repositories.document_repository import DocumentRepository
from rag.embeddings import EmbeddingService
from rag.pipeline import RAGPipeline
from rag.retrieval import RetrievalService
from rag.vector_index import VectorIndexService


DATASET_PATH = (
    PROJECT_ROOT / "tests" / "evaluation" / "rag_dataset.json"
)

EVALUATION_DIR = (
    PROJECT_ROOT / "tests" / "evaluation" / "results"
)

DATABASE_PATH = (
    settings.data_dir
    / "evaluation"
    / "cangaco_ai_experimental.sqlite3"
)

INDEX_PATH = (
    settings.data_dir
    / "evaluation"
    / "faiss_experimental.index"
)

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_DIMENSION = 384
RETRIEVAL_TOP_K = 5


def load_dataset() -> dict:
    """Carrega o conjunto de perguntas de avaliação."""

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_dataset_hash(dataset: dict) -> str:
    """Calcula um hash estável do conteúdo do conjunto de perguntas."""

    serialized_dataset = json.dumps(
        dataset,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        serialized_dataset.encode("utf-8")
    ).hexdigest()


def get_evaluation_questions(dataset: dict) -> list[tuple[str, dict]]:
    """Organiza todas as perguntas, preservando a ordem do dataset."""

    groups = [
        ("answerable", dataset["answerable"]),
        ("no_answer", dataset["no_answer"]),
    ]

    questions = []
    question_ids = set()

    for category, category_questions in groups:
        for question in category_questions:
            question_id = question["id"]

            if question_id in question_ids:
                raise ValueError(
                    f"ID de pergunta duplicado no dataset: {question_id}"
                )

            question_ids.add(question_id)
            questions.append((category, question))

    return questions


def build_pending_result(
    question: dict,
    category: str,
) -> dict:
    """Cria a estrutura inicial de uma pergunta ainda não executada."""

    result = {
        "id": question["id"],
        "category": category,
        "question": question["question"],
        "status": "pending",
    }

    if category == "answerable":
        result["expected_answer"] = question["expected_answer"]
        result["expected_references"] = question["references"]
    else:
        result["expected_behavior"] = question["expected_behavior"]

    return result


def create_rag_pipeline() -> RAGPipeline:
    """
    Cria o pipeline utilizando exclusivamente a base experimental.

    O SQLite e o FAISS são carregados sem reconstrução ou persistência
    de alterações.
    """

    if not DATABASE_PATH.is_file():
        raise FileNotFoundError(
            f"Banco experimental não encontrado: {DATABASE_PATH}"
        )

    if not INDEX_PATH.is_file():
        raise FileNotFoundError(
            f"Índice experimental não encontrado: {INDEX_PATH}"
        )

    db = Database(db_path=DATABASE_PATH)

    chunk_repository = ChunkRepository(db=db)
    document_repository = DocumentRepository(db=db)

    chunks = chunk_repository.list_all()

    if not chunks:
        raise RuntimeError(
            "A base experimental não possui chunks."
        )

    chunk_ids = [chunk.id for chunk in chunks]

    if any(chunk_id is None for chunk_id in chunk_ids):
        raise RuntimeError(
            "Existem chunks sem identificador no SQLite."
        )

    expected_ids = set(chunk_ids)

    if len(expected_ids) != len(chunk_ids):
        raise RuntimeError(
            "Foram encontrados identificadores duplicados no SQLite."
        )

    for chunk in chunks:
        if len(chunk.embedding) != EMBEDDING_DIMENSION:
            raise RuntimeError(
                f"Embedding inválido no chunk {chunk.id}."
            )

    # Carrega o índice existente sem reconstruí-lo.
    loaded_index = faiss.read_index(str(INDEX_PATH))

    if not isinstance(loaded_index, faiss.IndexIDMap2):
        raise TypeError(
            "O índice experimental não é IndexIDMap2."
        )

    if loaded_index.d != EMBEDDING_DIMENSION:
        raise RuntimeError(
            "A dimensão do índice FAISS é incompatível."
        )

    actual_ids = set(
        faiss.vector_to_array(
            loaded_index.id_map
        ).astype(np.int64).tolist()
    )

    if actual_ids != expected_ids:
        raise RuntimeError(
            "Inconsistência entre SQLite e FAISS. "
            f"Vetores ausentes: {len(expected_ids - actual_ids)}; "
            f"IDs inesperados: {len(actual_ids - expected_ids)}."
        )

    if loaded_index.ntotal != len(expected_ids):
        raise RuntimeError(
            "A quantidade de vetores do FAISS é incompatível."
        )

    vector_index = VectorIndexService(
        dimension=EMBEDDING_DIMENSION,
        index_path=INDEX_PATH,
    )

    # Injeta o índice existente sem chamar load_or_rebuild().
    vector_index._index = loaded_index

    embedding_service = EmbeddingService(
        model_name=EMBEDDING_MODEL,
        batch_size=4,
    )

    retrieval_service = RetrievalService(
        embedding_service=embedding_service,
        vector_index=vector_index,
        chunk_repository=chunk_repository,
    )

    llm_provider = GeminiProvider()
    llm_service = LLMService(provider=llm_provider)

    return RAGPipeline(
        retrieval_service=retrieval_service,
        llm_service=llm_service,
        document_repository=document_repository,
    )


def extract_citations(answer: str) -> list[int]:
    """Extrai identificadores de fontes citados na resposta."""

    return [
        int(reference)
        for reference in re.findall(r"\[(\d+)\]", answer)
    ]


def evaluate_question(
    rag_pipeline: RAGPipeline,
    question: dict,
    category: str,
) -> dict:
    """Executa uma pergunta e registra a resposta e suas fontes."""

    print(
        f"\nExecutando [{question['id']}] "
        f"{question['question']}",
        flush=True,
    )

    result = build_pending_result(question, category)

    start_time = time.perf_counter()

    try:
        response = rag_pipeline.query(
            question=question["question"],
        )

        elapsed_time = time.perf_counter() - start_time

        valid_reference_ids = {
            source.reference_id
            for source in response.sources
        }

        citations = extract_citations(response.answer)

        result.update({
            "status": "success",
            "duration_seconds": round(elapsed_time, 2),
            "answer": response.answer,
            "retrieved_count": response.retrieved_count,
            "sources": [
                {
                    "reference_id": source.reference_id,
                    "document_id": source.document_id,
                    "filename": source.filename,
                    "page_number": source.page_number,
                    "chunk_index": source.chunk_index,
                    "score": source.score,
                }
                for source in response.sources
            ],
            "citation_ids": citations,
            "invalid_citation_ids": sorted(
                set(citations) - valid_reference_ids
            ),
        })

        print(f"Tempo: {elapsed_time:.2f} segundos", flush=True)
        print(f"Resposta: {response.answer}", flush=True)
        print(
            f"Fontes recuperadas: {response.retrieved_count}",
            flush=True,
        )

    except Exception as exc:
        elapsed_time = time.perf_counter() - start_time

        result.update({
            "status": "error",
            "duration_seconds": round(elapsed_time, 2),
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        })

        print(
            f"ERRO após {elapsed_time:.2f} segundos: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )

    return result


def get_report_metadata(dataset: dict) -> dict:
    """Monta os metadados utilizados para identificar a avaliação."""

    return {
        "dataset_sha256": get_dataset_hash(dataset),
        "model": settings.gemini_model,
        "embedding_model": EMBEDDING_MODEL,
        "database": str(DATABASE_PATH.resolve()),
        "index": str(INDEX_PATH.resolve()),
        "retrieval_top_k": RETRIEVAL_TOP_K,
    }


def load_existing_report(
    report_path: Path,
    dataset: dict,
) -> tuple[dict, list[dict], list[dict]]:
    """
    Carrega e valida um relatório existente.

    Retorna os metadados, os resultados mais recentes e o histórico
    de tentativas.
    """

    with report_path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    if not isinstance(report, dict):
        raise ValueError("O relatório não possui uma estrutura válida.")

    if not isinstance(report.get("results"), list):
        raise ValueError(
            "O relatório não possui uma lista válida de resultados."
        )

    expected_metadata = get_report_metadata(dataset)

    for key, expected_value in expected_metadata.items():
        existing_value = report.get(key)

        if key == "dataset_sha256" and existing_value is None:
            print(
                "AVISO: relatório antigo sem hash do dataset. "
                "Será feita a validação das perguntas já registradas.",
                flush=True,
            )
            continue

        if existing_value != expected_value:
            raise ValueError(
                f"Não é possível retomar este relatório: "
                f"o campo '{key}' é incompatível.\n"
                f"Valor existente: {existing_value}\n"
                f"Valor atual: {expected_value}"
            )

    questions = {
        question["id"]: (category, question)
        for category, question in get_evaluation_questions(dataset)
    }

    existing_results = {}

    for result in report["results"]:
        question_id = result.get("id")

        if question_id not in questions:
            raise ValueError(
                f"O relatório contém um ID ausente no dataset atual: "
                f"{question_id}"
            )

        if question_id in existing_results:
            raise ValueError(
                f"O relatório contém resultados duplicados para "
                f"{question_id}."
            )

        category, question = questions[question_id]

        if (
            result.get("category") != category
            or result.get("question") != question["question"]
        ):
            raise ValueError(
                f"A pergunta {question_id} não corresponde ao dataset atual."
            )

        existing_results[question_id] = result

    # Preserva o histórico de relatórios gerados por versões anteriores.
    history = report.get("attempt_history")

    if history is None:
        history = [
            dict(result)
            for result in report["results"]
            if result.get("status") in ("success", "error")
        ]

    if not isinstance(history, list):
        raise ValueError(
            "O histórico de tentativas possui uma estrutura inválida."
        )

    for attempt in history:
        if not isinstance(attempt, dict):
            raise ValueError(
                "O histórico contém uma tentativa com estrutura inválida."
            )

        if attempt.get("id") not in questions:
            raise ValueError(
                "O histórico contém uma tentativa associada a uma "
                "pergunta inexistente no dataset atual."
            )

    ordered_results = []

    for category, question in get_evaluation_questions(dataset):
        question_id = question["id"]

        if question_id in existing_results:
            ordered_results.append(existing_results[question_id])
        else:
            ordered_results.append(
                build_pending_result(question, category)
            )

    metadata = {
        **expected_metadata,
        "created_at": report.get(
            "created_at",
            report.get(
                "evaluation_date",
                datetime.now().astimezone().isoformat(),
            ),
        ),
    }

    return metadata, ordered_results, history


def save_results(
    results: list[dict],
    attempt_history: list[dict],
    metadata: dict,
    output_path: Path,
) -> None:
    """Salva o relatório de forma atômica."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "evaluation_date": metadata["created_at"],
        "created_at": metadata["created_at"],
        "updated_at": datetime.now().astimezone().isoformat(),
        **get_report_metadata_from_metadata(metadata),
        "total_questions": len(results),
        "successful": sum(
            result["status"] == "success"
            for result in results
        ),
        "errors": sum(
            result["status"] == "error"
            for result in results
        ),
        "pending": sum(
            result["status"] == "pending"
            for result in results
        ),
        "running": sum(
            result["status"] == "running"
            for result in results
        ),
        "results": results,
        "attempt_history": attempt_history,
    }

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f"{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)

            json.dump(
                report,
                file,
                ensure_ascii=False,
                indent=4,
            )

            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, output_path)

    finally:
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()


def get_report_metadata_from_metadata(metadata: dict) -> dict:
    """Seleciona os metadados de configuração persistidos no relatório."""

    return {
        "dataset_sha256": metadata["dataset_sha256"],
        "model": metadata["model"],
        "embedding_model": metadata["embedding_model"],
        "database": metadata["database"],
        "index": metadata["index"],
        "retrieval_top_k": metadata["retrieval_top_k"],
    }


def parse_arguments() -> argparse.Namespace:
    """Configura os argumentos de linha de comando."""

    parser = argparse.ArgumentParser(
        description="Avaliação de geração e abstenção do Cangaço AI."
    )

    parser.add_argument(
        "--resume",
        type=Path,
        help="Caminho do relatório JSON que será retomado.",
    )

    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Repete também as perguntas que terminaram com erro.",
    )

    args = parser.parse_args()

    if args.retry_errors and args.resume is None:
        parser.error(
            "--retry-errors exige a utilização de --resume."
        )

    return args


def main() -> None:
    """Executa ou retoma a avaliação de geração e abstenção."""

    args = parse_arguments()

    dataset = load_dataset()
    evaluation_questions = get_evaluation_questions(dataset)

    if args.resume:
        output_path = args.resume.resolve()

        if not output_path.is_file():
            raise FileNotFoundError(
                f"Relatório para retomada não encontrado: {output_path}"
            )

        metadata, results, attempt_history = load_existing_report(
            report_path=output_path,
            dataset=dataset,
        )

        print("Retomando avaliação existente.")
        print(f"Relatório: {output_path}")

    else:
        output_path = (
            EVALUATION_DIR
            / f"generation_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json"
        )

        metadata = {
            **get_report_metadata(dataset),
            "created_at": datetime.now().astimezone().isoformat(),
        }

        results = [
            build_pending_result(question, category)
            for category, question in evaluation_questions
        ]

        attempt_history = []

    print("\n" + "=" * 72)
    print("AVALIAÇÃO DE GERAÇÃO E ABSTENÇÃO — CANGAÇO AI")
    print("=" * 72)

    print(f"Modelo Gemini: {settings.gemini_model}")
    print(f"Banco: {DATABASE_PATH}")
    print(f"Índice: {INDEX_PATH}")
    print(f"Arquivo de saída: {output_path}")

    if args.resume:
        print(
            f"Repetir perguntas com erro: "
            f"{'Sim' if args.retry_errors else 'Não'}"
        )

    # Salva o estado inicial antes de inicializar o pipeline.
    save_results(
        results=results,
        attempt_history=attempt_history,
        metadata=metadata,
        output_path=output_path,
    )

    print("\nValidando e inicializando o pipeline...")

    rag_pipeline = create_rag_pipeline()

    print("Pipeline inicializado com sucesso.")

    total = len(evaluation_questions)
    processed = 0
    skipped = 0

    results_by_id = {
        result["id"]: result
        for result in results
    }

    for current, (category, question) in enumerate(
        evaluation_questions,
        start=1,
    ):
        question_id = question["id"]
        previous_result = results_by_id[question_id]
        previous_status = previous_result["status"]

        should_skip = (
            previous_status == "success"
            or (
                previous_status == "error"
                and not args.retry_errors
            )
        )

        print("\n" + "-" * 72)
        print(f"AVALIAÇÃO {current}/{total} — {question_id}")

        if should_skip:
            skipped += 1

            print(
                f"Pergunta ignorada: resultado anterior com status "
                f"'{previous_status}'.",
                flush=True,
            )
            continue

        # Registra que a pergunta está em execução.
        # Se o processo for interrompido, ela poderá ser retomada.
        previous_result["status"] = "running"
        previous_result.pop("error_type", None)
        previous_result.pop("error_message", None)

        save_results(
            results=results,
            attempt_history=attempt_history,
            metadata=metadata,
            output_path=output_path,
        )

        result = evaluate_question(
            rag_pipeline=rag_pipeline,
            question=question,
            category=category,
        )

        attempt_number = (
            sum(
                attempt["id"] == question_id
                for attempt in attempt_history
            )
            + 1
        )

        result["attempt_number"] = attempt_number

        results_by_id[question_id] = result

        results = [
            results_by_id[item["id"]]
            for item in results
        ]

        # Mantém todas as tentativas concluídas.
        attempt_history.append(dict(result))

        save_results(
            results=results,
            attempt_history=attempt_history,
            metadata=metadata,
            output_path=output_path,
        )

        processed += 1

    successful = sum(
        result["status"] == "success"
        for result in results
    )

    errors = sum(
        result["status"] == "error"
        for result in results
    )

    pending = sum(
        result["status"] in ("pending", "running")
        for result in results
    )

    print("\n" + "=" * 72)
    print("AVALIAÇÃO FINALIZADA")
    print("=" * 72)

    print(f"Total de perguntas: {total}")
    print(f"Processadas nesta execução: {processed}")
    print(f"Ignoradas: {skipped}")
    print(f"Sucessos acumulados: {successful}")
    print(f"Erros acumulados: {errors}")
    print(f"Pendentes ou interrompidas: {pending}")

    print(f"\nRelatório salvo em:\n{output_path}")


if __name__ == "__main__":
    main()
