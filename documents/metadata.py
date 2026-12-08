
import hashlib
from pathlib import Path

from core.exceptions import DocumentProcessingError


def calculate_file_hash(file_path: Path) -> str:
    """Calcula o hash SHA-256 de um arquivo."""

    if not file_path.exists():
        raise DocumentProcessingError("Arquivo não encontrado.")

    if not file_path.is_file():
        raise DocumentProcessingError("O caminho informado não é um arquivo.")

    sha256 = hashlib.sha256()

    try:
        with file_path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                sha256.update(chunk)

        return sha256.hexdigest()

    except OSError as exc:
        raise DocumentProcessingError(
            f"Falha ao calcular o hash do arquivo: {exc}"
        ) from exc
