"""Unit tests for db.py read-only enforcement, schema inspection, and query limits."""

import sqlite3
from pathlib import Path

import pytest

from db import DatabaseError, SQLiteDatabase


@pytest.fixture()
def sample_db(tmp_path: Path) -> SQLiteDatabase:
    """Create a tiny temporary SQLite database for testing."""
    db_file = tmp_path / "test.db"
    conn = sqlite3.connect(db_file)
    conn.execute(
        "CREATE TABLE Artist (ArtistId INTEGER PRIMARY KEY, Name TEXT NOT NULL);"
    )
    conn.execute(
        "CREATE TABLE Album (AlbumId INTEGER PRIMARY KEY, Title TEXT, "
        "ArtistId INTEGER REFERENCES Artist(ArtistId));"
    )
    conn.executemany(
        "INSERT INTO Artist (ArtistId, Name) VALUES (?, ?);",
        [(1, "AC/DC"), (2, "Accept"), (3, "Aerosmith"), (4, "Alanis Morissette")],
    )
    conn.executemany(
        "INSERT INTO Album (AlbumId, Title, ArtistId) VALUES (?, ?, ?);",
        [(1, "For Those About To Rock", 1), (2, "Balls to the Wall", 2)],
    )
    conn.commit()
    conn.close()
    return SQLiteDatabase(db_path=db_file, timeout_seconds=1.0)


def test_read_only_blocks_insert(sample_db: SQLiteDatabase) -> None:
    """An INSERT must fail at the SQLite connection level."""
    with pytest.raises(DatabaseError):
        sample_db.run_query("INSERT INTO Artist (ArtistId, Name) VALUES (99, 'Hack');")


def test_read_only_blocks_delete(sample_db: SQLiteDatabase) -> None:
    """A DELETE must fail at the SQLite connection level."""
    with pytest.raises(DatabaseError):
        sample_db.run_query("DELETE FROM Artist WHERE ArtistId = 1;")


def test_read_only_blocks_drop(sample_db: SQLiteDatabase) -> None:
    """A DROP TABLE must fail at the SQLite connection level."""
    with pytest.raises(DatabaseError):
        sample_db.run_query("DROP TABLE Artist;")


def test_run_query_returns_columns_and_rows(sample_db: SQLiteDatabase) -> None:
    """A valid SELECT returns column names and matching rows."""
    cols, rows = sample_db.run_query("SELECT ArtistId, Name FROM Artist ORDER BY ArtistId;")
    assert cols == ["ArtistId", "Name"]
    assert len(rows) == 4
    assert rows[0] == (1, "AC/DC")


def test_run_query_enforces_row_limit(sample_db: SQLiteDatabase) -> None:
    """run_query respects the limit parameter."""
    cols, rows = sample_db.run_query("SELECT ArtistId, Name FROM Artist;", limit=2)
    assert cols == ["ArtistId", "Name"]
    assert len(rows) == 2


def test_get_schema_includes_create_and_samples(sample_db: SQLiteDatabase) -> None:
    """get_schema returns CREATE TABLE and up to 3 sample rows."""
    schema = sample_db.get_schema(tables=["Artist"])
    assert "CREATE TABLE Artist" in schema
    assert "Sample rows from Artist" in schema
    assert "AC/DC" in schema
    assert "Alanis Morissette" not in schema  # Only 3 sample rows


def test_get_foreign_keys(sample_db: SQLiteDatabase) -> None:
    """get_foreign_keys links Album and Artist."""
    fks = sample_db.get_foreign_keys()
    assert "Artist" in fks["Album"]
    assert "Album" in fks["Artist"]
