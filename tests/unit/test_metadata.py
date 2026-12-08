
import hashlib

import pytest

from core.exceptions import DocumentProcessingError
from documents.metadata import calculate_file_hash


def test_calculate_file_hash_returns_sha256(tmp_path):
    file_path = tmp_path / "documento.pdf"
    content = b"Conteudo de teste do documento."

    file_path.write_bytes(content)

    result = calculate_file_hash(file_path)

    expected = hashlib.sha256(content).hexdigest()

    assert result == expected


def test_calculate_file_hash_returns_consistent_result(tmp_path):
    file_path = tmp_path / "documento.pdf"
    file_path.write_bytes(b"Conteudo identico.")

    first_hash = calculate_file_hash(file_path)
    second_hash = calculate_file_hash(file_path)

    assert first_hash == second_hash


def test_calculate_file_hash_identifies_identical_files(tmp_path):
    first_file = tmp_path / "primeiro.pdf"
    second_file = tmp_path / "segundo.pdf"

    content = b"Mesmo conteudo em arquivos diferentes."

    first_file.write_bytes(content)
    second_file.write_bytes(content)

    assert calculate_file_hash(first_file) == calculate_file_hash(second_file)


def test_calculate_file_hash_identifies_different_contents(tmp_path):
    first_file = tmp_path / "primeiro.pdf"
    second_file = tmp_path / "segundo.pdf"

    first_file.write_bytes(b"Conteudo A")
    second_file.write_bytes(b"Conteudo B")

    assert calculate_file_hash(first_file) != calculate_file_hash(second_file)


def test_calculate_file_hash_rejects_nonexistent_file(tmp_path):
    file_path = tmp_path / "inexistente.pdf"

    with pytest.raises(
        DocumentProcessingError,
        match="Arquivo não encontrado",
    ):
        calculate_file_hash(file_path)


def test_calculate_file_hash_rejects_directory(tmp_path):
    with pytest.raises(
        DocumentProcessingError,
        match="não é um arquivo",
    ):
        calculate_file_hash(tmp_path)
