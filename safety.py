"""SQL safety validator using sqlglot to enforce read-only single-SELECT queries."""

from __future__ import annotations

from typing import Iterable

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError


_FORBIDDEN_EXPRESSIONS = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Command,
    exp.Pragma,
)


def validate_sql(
    sql: str,
    valid_tables: Iterable[str],
    default_limit: int = 100,
) -> tuple[bool, str]:
    """Validate that `sql` is a single read-only SELECT referencing known tables.

    Returns:
        (True, normalized_sql_with_limit) if valid, or
        (False, error_message) if rejected.
    """
    cleaned = (sql or "").strip()
    if not cleaned:
        return False, "Empty SQL query."

    try:
        statements = sqlglot.parse(cleaned, read="sqlite")
    except ParseError as exc:
        return False, f"SQL syntax error: {exc}"

    # Filter out trailing empty statements from a trailing semicolon
    statements = [stmt for stmt in statements if stmt is not None]
    if len(statements) == 0:
        return False, "Empty SQL query."
    if len(statements) > 1:
        return False, "Multiple SQL statements are not allowed; provide a single SELECT."

    ast = statements[0]

    # Reject anything that is not a SELECT (WITH ... SELECT parses as Select or Union/etc.)
    if not isinstance(ast, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        return (
            False,
            f"Only SELECT (or WITH ... SELECT) queries are allowed; got {type(ast).__name__}.",
        )

    # Extra defense: ensure no DML/DDL nodes exist anywhere in the AST
    for forbidden in _FORBIDDEN_EXPRESSIONS:
        if ast.find(forbidden) is not None:
            return False, f"Forbidden SQL operation detected: {forbidden.__name__}."

    # Collect CTE names so they are not flagged as missing tables
    cte_names = {
        cte.alias_or_name.lower()
        for cte in ast.find_all(exp.CTE)
        if cte.alias_or_name
    }

    allowed_lower = {t.lower() for t in valid_tables}
    referenced_tables = [
        tbl.name for tbl in ast.find_all(exp.Table) if tbl.name
    ]
    unknown = [
        name
        for name in referenced_tables
        if name.lower() not in allowed_lower and name.lower() not in cte_names
    ]
    if unknown:
        known_list = ", ".join(sorted(valid_tables))
        return (
            False,
            f"Unknown table(s): {', '.join(unknown)}. Available tables: {known_list}.",
        )

    # Add a LIMIT if none is present on the outer query
    if ast.args.get("limit") is None:
        ast = ast.limit(default_limit)

    return True, ast.sql(dialect="sqlite")
