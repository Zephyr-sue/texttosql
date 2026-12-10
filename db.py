"""Read-only SQLite database layer providing schema inspection and timed query execution."""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Protocol

import yaml
from dotenv import load_dotenv

load_dotenv()


class DatabaseError(Exception):
    """Raised when a database connection, query, or timeout error occurs."""


class DatabaseInterface(Protocol):
    """Minimal data-layer interface so other backends (e.g. PostgreSQL) can be added later."""

    def get_schema(self, tables: list[str] | None = None) -> str:
        """Return schema text for the requested tables (or all tables)."""
        ...

    def run_query(self, sql: str, limit: int = 100) -> tuple[list[str], list[tuple[Any, ...]]]:
        """Execute a read-only SQL query and return (columns, rows)."""
        ...


def _load_descriptions(descriptions_path: Path | None = None) -> dict[str, Any]:
    """Load optional human-written table and column descriptions from YAML."""
    path = descriptions_path or (Path(__file__).resolve().parent / "table_descriptions.yaml")
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("tables", {})


class SQLiteDatabase:
    """Read-only SQLite database wrapper with schema formatting and query timeouts."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        descriptions_path: str | Path | None = None,
        timeout_seconds: float = 5.0,
    ) -> None:
        raw_path = db_path or os.getenv("DB_PATH", "data/chinook.db")
        resolved = Path(raw_path)
        if not resolved.is_absolute():
            resolved = Path(__file__).resolve().parent / resolved
        self.db_path = resolved
        self.timeout_seconds = timeout_seconds
        self.descriptions = _load_descriptions(
            Path(descriptions_path) if descriptions_path else None
        )

    def _connect(self) -> sqlite3.Connection:
        """Open a strictly read-only SQLite connection using URI mode=ro."""
        if not self.db_path.exists():
            raise DatabaseError(
                f"Database file not found at '{self.db_path}'. "
                "Run `python scripts/download_sample_db.py` first."
            )
        uri = f"file:{self.db_path.as_posix()}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            # Enforce read-only at SQLite pragma level as well
            conn.execute("PRAGMA query_only = ON;")
            return conn
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to open read-only database: {exc}") from exc

    def get_table_names(self) -> list[str]:
        """Return all user table names in the SQLite database."""
        with self._connect() as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' "
                "ORDER BY name;"
            )
            return [row[0] for row in cursor.fetchall()]

    def get_foreign_keys(self) -> dict[str, set[str]]:
        """Return an undirected adjacency map of tables linked by foreign keys."""
        tables = self.get_table_names()
        links: dict[str, set[str]] = {t: set() for t in tables}
        with self._connect() as conn:
            for table in tables:
                safe_table = table.replace('"', '""')
                cursor = conn.execute(f'PRAGMA foreign_key_list("{safe_table}");')
                for row in cursor.fetchall():
                    # PRAGMA foreign_key_list column 2 is the referenced table name
                    ref_table = row[2]
                    if ref_table in links:
                        links[table].add(ref_table)
                        links[ref_table].add(table)
        return links

    def get_table_columns(self, table: str) -> list[str]:
        """Return column names for a given table."""
        safe_table = table.replace('"', '""')
        with self._connect() as conn:
            cursor = conn.execute(f'PRAGMA table_info("{safe_table}");')
            return [row[1] for row in cursor.fetchall()]

    def get_schema(self, tables: list[str] | None = None) -> str:
        """Return CREATE TABLE statements, optional descriptions, and up to 3 sample rows."""
        all_tables = self.get_table_names()
        if tables is None:
            selected = all_tables
        else:
            wanted = {t.lower(): t for t in tables}
            selected = [t for t in all_tables if t.lower() in wanted]

        parts: list[str] = []
        with self._connect() as conn:
            for table in selected:
                cursor = conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name=?;",
                    (table,),
                )
                row = cursor.fetchone()
                if not row or not row[0]:
                    continue
                create_sql = row[0].strip()

                block_lines: list[str] = []
                desc_info = self.descriptions.get(table, {})
                if isinstance(desc_info, dict) and desc_info.get("description"):
                    block_lines.append(f"-- Table {table}: {desc_info['description']}")
                col_descs = desc_info.get("columns", {}) if isinstance(desc_info, dict) else {}
                for col_name, col_desc in col_descs.items():
                    block_lines.append(f"--   {col_name}: {col_desc}")

                block_lines.append(f"{create_sql};")

                # Append up to 3 sample rows as SQL comments
                safe_table = table.replace('"', '""')
                sample_cur = conn.execute(f'SELECT * FROM "{safe_table}" LIMIT 3;')
                col_names = [d[0] for d in sample_cur.description or []]
                sample_rows = sample_cur.fetchall()
                if sample_rows:
                    block_lines.append(f"/* Sample rows from {table}:")
                    block_lines.append("   " + " | ".join(col_names))
                    for s_row in sample_rows:
                        formatted = ", ".join(repr(v) for v in s_row)
                        block_lines.append(f"   ({formatted})")
                    block_lines.append("*/")

                parts.append("\n".join(block_lines))

        return "\n\n".join(parts)

    def run_query(
        self, sql: str, limit: int = 100
    ) -> tuple[list[str], list[tuple[Any, ...]]]:
        """Run a read-only SQL query with a row limit and execution timeout."""
        conn = self._connect()
        start = time.monotonic()

        def _progress_handler() -> int:
            if time.monotonic() - start > self.timeout_seconds:
                return 1  # Non-zero aborts the SQLite query
            return 0

        conn.set_progress_handler(_progress_handler, 10000)
        try:
            cursor = conn.execute(sql)
            columns = [desc[0] for desc in (cursor.description or [])]
            rows = cursor.fetchmany(limit)
            return columns, rows
        except sqlite3.OperationalError as exc:
            msg = str(exc)
            if "interrupted" in msg.lower():
                raise DatabaseError(
                    f"Query timed out after {self.timeout_seconds:.1f} seconds."
                ) from exc
            raise DatabaseError(f"SQL execution error: {msg}") from exc
        except sqlite3.Error as exc:
            raise DatabaseError(f"Database error: {exc}") from exc
        finally:
            conn.set_progress_handler(None, 0)
            conn.close()


_default_db: SQLiteDatabase | None = None


def get_default_db() -> SQLiteDatabase:
    """Return a lazily initialized default SQLiteDatabase instance."""
    global _default_db
    if _default_db is None:
        _default_db = SQLiteDatabase()
    return _default_db


def get_schema(tables: list[str] | None = None) -> str:
    """Convenience wrapper around the default database's get_schema()."""
    return get_default_db().get_schema(tables=tables)


def run_query(sql: str, limit: int = 100) -> tuple[list[str], list[tuple[Any, ...]]]:
    """Convenience wrapper around the default database's run_query()."""
    return get_default_db().run_query(sql=sql, limit=limit)
