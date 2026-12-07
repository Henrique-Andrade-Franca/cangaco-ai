
import sqlite3

from database.connection import Database


def test_initialize_creates_database_and_tables(tmp_path):
    db_path = tmp_path / "test.sqlite3"
    database = Database(db_path)

    database.initialize()

    assert db_path.exists()

    with database.connection() as connection:
        tables = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            """
        ).fetchall()

    table_names = {row["name"] for row in tables}

    assert "documents" in table_names
    assert "chunks" in table_names


def test_chunks_have_foreign_key(tmp_path):
    database = Database(tmp_path / "test.sqlite3")
    database.initialize()

    with database.connection() as connection:
        foreign_keys = connection.execute(
            "PRAGMA foreign_key_list(chunks)"
        ).fetchall()

    assert any(row["table"] == "documents" for row in foreign_keys)


def test_connection_rolls_back_on_error(tmp_path):
    database = Database(tmp_path / "test.sqlite3")
    database.initialize()

    try:
        with database.connection() as connection:
            connection.execute(
                """
                INSERT INTO documents (
                    id, filename, file_hash, file_size
                )
                VALUES ('1', 'test.pdf', 'hash1', 100)
                """
            )
            raise RuntimeError("Erro simulado")
    except RuntimeError:
        pass

    with database.connection() as connection:
        result = connection.execute(
            "SELECT COUNT(*) FROM documents"
        ).fetchone()[0]

    assert result == 0


def test_foreign_key_prevents_orphan_chunks(tmp_path):
    database = Database(tmp_path / "test.sqlite3")
    database.initialize()

    with database.connection() as connection:
        try:
            connection.execute(
                """
                INSERT INTO chunks (
                    document_id, page_number, chunk_index,
                    text, embedding, embedding_dimension
                )
                VALUES ('inexistente', 1, 0, 'Teste', X'00', 384)
                """
            )
        except sqlite3.IntegrityError:
            pass
        else:
            raise AssertionError("A chave estrangeira deveria impedir o registro.")
