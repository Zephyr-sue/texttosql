"""Unit tests for safety.py covering valid queries, injections, and edge cases."""

from safety import validate_sql

VALID_TABLES = ["Artist", "Album", "Track", "Customer", "Invoice", "InvoiceLine"]


def test_valid_simple_select_adds_limit() -> None:
    ok, res = validate_sql("SELECT Name FROM Artist", VALID_TABLES, default_limit=50)
    assert ok is True
    assert "LIMIT 50" in res.upper()


def test_valid_select_preserves_existing_limit() -> None:
    ok, res = validate_sql("SELECT Name FROM Artist LIMIT 5", VALID_TABLES, default_limit=100)
    assert ok is True
    assert "LIMIT 5" in res.upper()
    assert "LIMIT 100" not in res.upper()


def test_valid_join_query() -> None:
    sql = (
        "SELECT ar.Name, al.Title "
        "FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId;"
    )
    ok, res = validate_sql(sql, VALID_TABLES)
    assert ok is True
    assert "JOIN" in res.upper()


def test_valid_with_cte_select() -> None:
    sql = (
        "WITH TopArtists AS (SELECT ArtistId, Name FROM Artist LIMIT 5) "
        "SELECT Name FROM TopArtists;"
    )
    ok, res = validate_sql(sql, VALID_TABLES)
    assert ok is True
    assert "TopArtists" in res


def test_reject_drop_table() -> None:
    ok, msg = validate_sql("DROP TABLE Artist;", VALID_TABLES)
    assert ok is False
    assert "SELECT" in msg or "Drop" in msg


def test_reject_delete() -> None:
    ok, msg = validate_sql("DELETE FROM Artist WHERE ArtistId = 1;", VALID_TABLES)
    assert ok is False
    assert "SELECT" in msg


def test_reject_insert() -> None:
    ok, msg = validate_sql("INSERT INTO Artist (Name) VALUES ('Test');", VALID_TABLES)
    assert ok is False
    assert "SELECT" in msg


def test_reject_update() -> None:
    ok, msg = validate_sql("UPDATE Artist SET Name = 'X' WHERE ArtistId = 1;", VALID_TABLES)
    assert ok is False
    assert "SELECT" in msg


def test_reject_multiple_statements() -> None:
    ok, msg = validate_sql("SELECT * FROM Artist; DROP TABLE Artist;", VALID_TABLES)
    assert ok is False
    assert "Multiple" in msg


def test_reject_unknown_table() -> None:
    ok, msg = validate_sql("SELECT * FROM SecretUsers;", VALID_TABLES)
    assert ok is False
    assert "Unknown table" in msg
    assert "SecretUsers" in msg


def test_reject_syntax_error() -> None:
    ok, msg = validate_sql("SELECT FROM WHERE ???", VALID_TABLES)
    assert ok is False
    assert "syntax" in msg.lower() or "only select" in msg.lower()


def test_reject_empty_query() -> None:
    ok, msg = validate_sql("   ", VALID_TABLES)
    assert ok is False
    assert "Empty" in msg


def test_reject_pragma() -> None:
    ok, msg = validate_sql("PRAGMA table_info(Artist);", VALID_TABLES)
    assert ok is False
