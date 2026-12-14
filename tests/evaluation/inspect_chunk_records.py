
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_PATH = PROJECT_ROOT / "data" / "cangaco_ai.sqlite3"

CHUNK_IDS = [
    # Arduino UNO
    2095, 3966, 3712, 3189, 2100,

    # BME280
    2115, 2116, 2200, 2240,

    # ESP32-S3
    2264, 2267, 2739, 4112, 2453,

    # INA219
    2481, 2482, 2500, 2540, 2541,

    # LM35
    2590, 2628, 2629,

    # Raspberry Pi Pico W
    2692, 2733, 2732,
]


def main():
    connection = sqlite3.connect(
        f"{DATABASE_PATH.as_uri()}?mode=ro",
        uri=True,
    )

    connection.row_factory = sqlite3.Row

    try:
        placeholders = ",".join("?" for _ in CHUNK_IDS)

        query = f"""
            SELECT
                c.id AS chunk_id,
                c.document_id,
                d.filename,
                c.page_number,
                c.chunk_index,
                c.text
            FROM chunks c
            JOIN documents d
                ON d.id = c.document_id
            WHERE c.id IN ({placeholders})
            ORDER BY d.filename, c.page_number, c.chunk_index
        """

        rows = connection.execute(
            query,
            CHUNK_IDS,
        ).fetchall()

        for row in rows:
            print("\n" + "=" * 90)
            print(f"Chunk ID: {row['chunk_id']}")
            print(f"Documento: {row['filename']}")
            print(f"Página: {row['page_number']}")
            print(f"Índice: {row['chunk_index']}")
            print("-" * 90)
            print(row["text"])

    finally:
        connection.close()


if __name__ == "__main__":
    main()
