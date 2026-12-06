
import pytest

from rag.chunking import split_text_into_chunks


def test_split_text_into_chunks_success():
    pages = [{"page": 1, "text": "A" * 2000}]

    chunks = split_text_into_chunks(pages)

    assert len(chunks) == 3
    assert len(chunks[0]["text"]) == 1000
    assert len(chunks[1]["text"]) == 1000
    assert len(chunks[2]["text"]) == 300


def test_preserve_page_numbers():
    pages = [
        {"page": 1, "text": "Texto da primeira página."},
        {"page": 2, "text": "Texto da segunda página."},
    ]

    chunks = split_text_into_chunks(pages)

    assert chunks[0]["page"] == 1
    assert chunks[1]["page"] == 2


def test_ignore_empty_pages():
    pages = [{"page": 1, "text": "   "}]

    assert split_text_into_chunks(pages) == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        split_text_into_chunks([], chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        split_text_into_chunks([], chunk_size=100, chunk_overlap=100)
