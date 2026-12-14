
from typing import TypedDict


class TextChunk(TypedDict):
    page: int
    chunk_index: int
    text: str


def split_text_into_chunks(
    pages: list[dict[str, str | int]],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    if chunk_size <= 0:
        raise ValueError("O tamanho do chunk deve ser positivo.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "A sobreposição deve ser não negativa e menor que o chunk."
        )

    chunks: list[TextChunk] = []
    step = chunk_size - chunk_overlap

    for page_data in pages:
        page_number = int(page_data["page"])
        text = str(page_data["text"]).strip()

        if not text:
            continue

        chunk_index = 0
        starts = list(range(0, len(text), step))
        merge_final_tail = False

        if len(starts) > 1:
            final_start = starts[-1]
            new_content_size = len(text) - final_start - chunk_overlap

            if new_content_size < chunk_overlap:
                starts.pop()
                merge_final_tail = True

        for index, start in enumerate(starts):
            if merge_final_tail and index == len(starts) - 1:
                chunk_text = text[start:]
            else:
                chunk_text = text[start:start + chunk_size]

            chunk_text = chunk_text.strip()

            if chunk_text:
                chunks.append({
                    "page": page_number,
                    "chunk_index": chunk_index,
                    "text": chunk_text,
                })
                chunk_index += 1

    return chunks
