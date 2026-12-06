
import pymupdf
import pytest

from core.exceptions import DocumentProcessingError
from rag.extraction import extract_pdf_text


def create_test_pdf(path):
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Cangaco AI - Teste de extracao.")
    document.save(path)
    document.close()


def test_extract_pdf_text_success(tmp_path):
    pdf_path = tmp_path / "teste.pdf"
    create_test_pdf(pdf_path)

    result = extract_pdf_text(pdf_path)

    assert len(result) == 1
    assert result[0]["page"] == 1
    assert "Cangaco AI" in result[0]["text"]


def test_extract_pdf_text_file_not_found(tmp_path):
    with pytest.raises(DocumentProcessingError):
        extract_pdf_text(tmp_path / "inexistente.pdf")


def test_extract_pdf_text_invalid_extension(tmp_path):
    file_path = tmp_path / "teste.txt"
    file_path.write_text("Conteudo de teste")

    with pytest.raises(DocumentProcessingError):
        extract_pdf_text(file_path)


def test_extract_pdf_text_without_text(tmp_path):
    pdf_path = tmp_path / "vazio.pdf"

    document = pymupdf.open()
    document.new_page()
    document.save(pdf_path)
    document.close()

    with pytest.raises(DocumentProcessingError):
        extract_pdf_text(pdf_path)
