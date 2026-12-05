
from pathlib import Path

from core.exceptions import CangacoAIError


ALLOWED_DOCUMENT_EXTENSIONS = {".pdf"}
MAX_UPLOAD_SIZE_MB = 50


def validate_document(file_name: str, file_size: int) -> None:
    extension = Path(file_name).suffix.lower()

    if extension not in ALLOWED_DOCUMENT_EXTENSIONS:
        raise CangacoAIError(
            f"Formato não permitido: {extension}"
        )

    max_size = MAX_UPLOAD_SIZE_MB * 1024 * 1024

    if file_size <= 0:
        raise CangacoAIError("O arquivo está vazio.")

    if file_size > max_size:
        raise CangacoAIError(
            f"Arquivo excede o limite de {MAX_UPLOAD_SIZE_MB} MB."
        )
