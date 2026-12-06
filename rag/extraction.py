
from pathlib import Path

import pymupdf

from core.exceptions import DocumentProcessingError
from core.security import validate_document


def extract_pdf_text(file_path: Path) -> list[dict[str, str | int]]:
    if not file_path.exists():
        raise DocumentProcessingError("Arquivo não encontrado.")

    try:
        validate_document(file_path.name, file_path.stat().st_size)

        pages = []

        with pymupdf.open(file_path) as document:
            if document.is_encrypted:
                raise DocumentProcessingError(
                    "PDF protegido por senha não é suportado."
                )

            for page_number, page in enumerate(document, start=1):
                text = page.get_text("text").strip()

                if text:
                    pages.append({
                        "page": page_number,
                        "text": text,
                    })

        if not pages:
            raise DocumentProcessingError(
                "Nenhum texto extraível foi encontrado no PDF."
            )

        return pages

    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise DocumentProcessingError(
            f"Falha ao processar o PDF: {exc}"
        ) from exc
