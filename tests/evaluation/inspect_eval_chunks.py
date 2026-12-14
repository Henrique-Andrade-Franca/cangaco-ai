
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_PATH = PROJECT_ROOT / "data" / "cangaco_ai.sqlite3"

TARGET_PAGES = {
    "arduino_uno_rev3_datasheet.pdf": [5],
    "bme280_datasheet.pdf": [2, 32],
    "esp32_s3_datasheet.pdf": [1, 3],
    "ina219_datasheet.pdf": [1, 19, 20],
    "lm35_datasheet.pdf": [1],
    "RP-008312-DS-3-pico-w-datasheet.pdf": [4],
}

if not DATABASE_PATH.exists():
    raise FileNotFoundError(
        f"Banco de dados não encontrado: {DATABASE_PATH.resolve()}"
    )

connection_uri = f"{DATABASE_PATH.resolve().as_uri()}?mode=ro"

with sqlite3.connect(connection_uri, uri=True) as connection:
    connection.row_factory = sqlite3.Row

    for filename, pages in TARGET_PAGES.items():
        print("\n" + "=" * 90)
        print(f"DOCUMENTO: {filename}")
        print("=" * 90)

        for page in pages:
            rows = connection.execute(
                """
                SELECT
                    c.id,
                    c.page_number,
                    c.chunk_index,
                    c.text
                FROM chunks AS c
                INNER JOIN documents AS d
                    ON d.id = c.document_id
                WHERE d.filename = ?
                  AND c.page_number = ?
                ORDER BY c.chunk_index
                """,
                (filename, page),
            ).fetchall()

            print(f"\n--- PÁGINA {page} | {len(rows)} chunks ---")

            for row in rows:
                print("\n" + "-" * 70)
                print(
                    f"ID: {row['id']} | "
                    f"Índice: {row['chunk_index']} | "
                    f"Página: {row['page_number']}"
                )
                print("-" * 70)
                print(row["text"])

print("\nInspeção concluída. Nenhum dado foi alterado.")
