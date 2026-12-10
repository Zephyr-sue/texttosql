"""Unit tests for agent.py fence stripping and retry loop using a mocked LLM."""

import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage

from agent import answer, strip_markdown_fences
from db import SQLiteDatabase
from schema_index import SchemaIndex


@pytest.mark.parametrize(
    ("raw_output", "expected_prefix"),
    [
        ("```sql\nSELECT Name FROM Artist;\n```", "SELECT Name FROM Artist;"),
        ("```\nSELECT Name FROM Artist\n```", "SELECT Name FROM Artist"),
        (
            "Here is the query:\n```sqlite\nSELECT COUNT(*) FROM Artist;\n```",
            "SELECT COUNT(*) FROM Artist;",
        ),
        (
            "Sure! Here is the SQLite query:\nSELECT Name FROM Artist LIMIT 3;",
            "SELECT Name FROM Artist LIMIT 3;",
        ),
        (
            "To answer your question, you can run: WITH cte AS (SELECT 1) SELECT * FROM cte;",
            "WITH cte AS (SELECT 1) SELECT * FROM cte;",
        ),
    ],
)
def test_strip_markdown_fences_messy_outputs(raw_output: str, expected_prefix: str) -> None:
    """strip_markdown_fences handles code fences and leading prose."""
    assert strip_markdown_fences(raw_output) == expected_prefix


def test_agent_retries_on_bad_sql_then_succeeds(tmp_path: Path) -> None:
    """The agent recovers when the first SQL has an unknown table, then succeeds."""
    db_file = tmp_path / "mini.db"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE Artist (ArtistId INTEGER PRIMARY KEY, Name TEXT);")
    conn.execute("INSERT INTO Artist VALUES (1, 'AC/DC');")
    conn.commit()
    conn.close()

    db = SQLiteDatabase(db_path=db_file)
    index = SchemaIndex(db=db)

    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = [
        AIMessage(content="```sql\nSELECT Name FROM WrongTable;\n```"),
        AIMessage(content="```sql\nSELECT Name FROM Artist;\n```"),
        AIMessage(content="The only artist in the database is AC/DC."),
    ]

    result = answer(
        "List all artists",
        db=db,
        index=index,
        llm=mock_llm,
        use_retrieval=False,
    )

    assert result["success"] is True
    assert result["attempts"] == 2
    assert result["rows"] == [("AC/DC",)]
    assert result["trace"][0]["status"] == "validation_error"
    assert result["trace"][1]["status"] == "success"
    assert "AC/DC" in result["summary"]
