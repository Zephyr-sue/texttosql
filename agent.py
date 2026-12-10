"""Explicit Text-to-SQL agent loop: select tables, generate SQL, validate, execute, and retry."""

from __future__ import annotations

import re
from typing import Any

from db import DatabaseError, SQLiteDatabase, get_default_db
from llm import get_llm, invoke_llm
from prompts import ANSWER_PROMPT, FIX_PROMPT, REVIEW_PROMPT, SQL_PROMPT
from safety import validate_sql
from schema_index import SchemaIndex

_FENCE_RE = re.compile(r"```(?:sqlite|sql)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)
_SQL_START_RE = re.compile(r"\b(WITH|SELECT)\b", re.IGNORECASE)


def strip_markdown_fences(text: str) -> str:
    """Clean markdown code fences and leading prose from LLM SQL output."""
    if not text:
        return ""

    cleaned = text.strip()
    match = _FENCE_RE.search(cleaned)
    if match:
        cleaned = match.group(1).strip()
    else:
        # Remove leading conversational text like "Here is the query:" before SELECT/WITH
        start_match = _SQL_START_RE.search(cleaned)
        if start_match and start_match.start() > 0:
            prefix = cleaned[: start_match.start()].strip()
            # Only strip prefix if it looks like prose (not SQL comments)
            if not prefix.startswith("--") and not prefix.startswith("/*"):
                cleaned = cleaned[start_match.start() :].strip()

    # Strip trailing markdown fence remnants if any
    cleaned = cleaned.replace("```", "").strip()
    return cleaned


def answer(
    question: str,
    provider: str | None = None,
    use_retrieval: bool | None = None,
    db: SQLiteDatabase | None = None,
    index: SchemaIndex | None = None,
    llm: Any | None = None,
    max_attempts: int = 3,
    row_limit: int = 100,
) -> dict[str, Any]:
    """Run the Text-to-SQL agent loop for a plain-English question."""
    database = db or get_default_db()
    schema_index = index or SchemaIndex(db=database)
    chat_model = llm or get_llm(provider=provider, temperature=0.0)

    all_tables = database.get_table_names()
    selected_tables = schema_index.select_tables(
        question, k=5, use_retrieval=use_retrieval
    )
    schema = database.get_schema(selected_tables)

    raw_sql = invoke_llm(
        chat_model,
        SQL_PROMPT.format(schema=schema, question=question),
    )

    trace: list[dict[str, Any]] = []
    columns: list[str] = []
    rows: list[tuple[Any, ...]] = []
    final_sql = ""
    last_error = ""
    success = False
    attempts_used = 0

    for attempt in range(1, max_attempts + 1):
        attempts_used = attempt
        candidate_sql = strip_markdown_fences(raw_sql)
        final_sql = candidate_sql

        ok, result_or_msg = validate_sql(
            candidate_sql, valid_tables=all_tables, default_limit=row_limit
        )
        if not ok:
            last_error = result_or_msg
            trace.append(
                {
                    "attempt": attempt,
                    "sql": candidate_sql,
                    "status": "validation_error",
                    "error": last_error,
                }
            )
            if attempt < max_attempts:
                raw_sql = invoke_llm(
                    chat_model,
                    FIX_PROMPT.format(
                        schema=schema,
                        question=question,
                        sql=candidate_sql,
                        error=last_error,
                    ),
                )
            continue

        validated_sql = result_or_msg
        final_sql = validated_sql

        try:
            columns, rows = database.run_query(validated_sql, limit=row_limit)
        except DatabaseError as exc:
            last_error = str(exc)
            trace.append(
                {
                    "attempt": attempt,
                    "sql": validated_sql,
                    "status": "execution_error",
                    "error": last_error,
                }
            )
            if attempt < max_attempts:
                raw_sql = invoke_llm(
                    chat_model,
                    FIX_PROMPT.format(
                        schema=schema,
                        question=question,
                        sql=validated_sql,
                        error=last_error,
                    ),
                )
            continue

        if len(rows) == 0 and attempt < max_attempts:
            trace.append(
                {
                    "attempt": attempt,
                    "sql": validated_sql,
                    "status": "empty_result_review",
                    "error": "Query returned 0 rows; reviewing query.",
                }
            )
            raw_sql = invoke_llm(
                chat_model,
                REVIEW_PROMPT.format(
                    schema=schema,
                    question=question,
                    sql=validated_sql,
                ),
            )
            continue

        trace.append(
            {
                "attempt": attempt,
                "sql": validated_sql,
                "status": "success",
                "error": None,
                "row_count": len(rows),
            }
        )
        success = True
        break

    if not success:
        return {
            "question": question,
            "tables": selected_tables,
            "sql": final_sql,
            "columns": [],
            "rows": [],
            "summary": (
                f"I could not answer this question after {attempts_used} attempts. "
                f"Last error: {last_error}"
            ),
            "attempts": attempts_used,
            "trace": trace,
            "success": False,
        }

    # Format up to 50 rows for the summary prompt to keep context concise
    preview_rows = rows[:50]
    summary = invoke_llm(
        chat_model,
        ANSWER_PROMPT.format(
            question=question,
            sql=final_sql,
            columns=columns,
            rows=preview_rows,
        ),
    )

    return {
        "question": question,
        "tables": selected_tables,
        "sql": final_sql,
        "columns": columns,
        "rows": rows,
        "summary": summary,
        "attempts": attempts_used,
        "trace": trace,
        "success": True,
    }
