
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


def test_chunk_overlap_is_preserved():
    pages = [{"page": 1, "text": "A" * 2000}]

    chunks = split_text_into_chunks(pages)

    assert chunks[0]["text"][-150:] == chunks[1]["text"][:150]
    assert chunks[1]["text"][-150:] == chunks[2]["text"][:150]


def test_chunk_indexes_are_sequential_per_page():
    pages = [
        {"page": 1, "text": "A" * 2000},
        {"page": 2, "text": "B" * 2000},
    ]

    chunks = split_text_into_chunks(pages)

    page_one_chunks = [chunk for chunk in chunks if chunk["page"] == 1]
    page_two_chunks = [chunk for chunk in chunks if chunk["page"] == 2]

    assert [chunk["chunk_index"] for chunk in page_one_chunks] == [0, 1, 2]
    assert [chunk["chunk_index"] for chunk in page_two_chunks] == [0, 1, 2]


def test_chunk_content_is_preserved():
    text = "A" * 2000
    pages = [{"page": 1, "text": text}]

    chunks = split_text_into_chunks(pages)

    reconstructed = chunks[0]["text"] + "".join(
        chunk["text"][150:] for chunk in chunks[1:]
    )

    assert reconstructed == text


def test_avoid_redundant_final_chunk():
    pages = [{"page": 1, "text": "A" * 1001}]

    chunks = split_text_into_chunks(pages)

    assert len(chunks) == 1
    assert len(chunks[0]["text"]) == 1001

@pytest.mark.parametrize(
    ("text_length", "expected_chunk_lengths"),
    [
        (1000, [1000]),
        (1001, [1001]),
        (1149, [1149]),
        (1150, [1000, 300]),
        (1850, [1000, 1000]),
        (1851, [1000, 1001]),
        (1999, [1000, 1149]),
        (2000, [1000, 1000, 300]),
    ],
)
def test_chunk_lengths_at_boundaries(
    text_length,
    expected_chunk_lengths,
):
    pages = [{"page": 1, "text": "A" * text_length}]

    chunks = split_text_into_chunks(pages)

    assert [len(chunk["text"]) for chunk in chunks] == (
        expected_chunk_lengths
    )

def test_chunks_do_not_mix_different_pages():
    pages = [
        {"page": 1, "text": "A" * 2000},
        {"page": 2, "text": "B" * 2000},
    ]

    chunks = split_text_into_chunks(pages)

    assert all(
        set(chunk["text"]) == {"A"}
        for chunk in chunks
        if chunk["page"] == 1
    )

    assert all(
        set(chunk["text"]) == {"B"}
        for chunk in chunks
        if chunk["page"] == 2
    )
