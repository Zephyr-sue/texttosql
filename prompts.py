"""Centralized prompt templates for SQL generation, error fixing, review, and answering."""

SQL_PROMPT = """You are an expert SQLite database assistant.
Given the SQLite schema below, write a single valid SQLite SELECT query that answers the user's question.

Rules:
- SQL dialect: SQLite.
- Return ONLY the SQL query, with no explanation, no markdown, and no commentary.
- Use ONLY the tables and columns shown in the schema below.
- Prefer explicit column names over SELECT *.
- Do not modify the database (SELECT or WITH ... SELECT only).

Schema:
{schema}

Question: {question}

SQL:"""

FIX_PROMPT = """The SQLite query you generated failed validation or execution.
Fix the query using the exact error message and the schema below.

Rules:
- SQL dialect: SQLite.
- Return ONLY the corrected SQL query, with no explanation or markdown.
- Use ONLY the tables and columns shown in the schema below.
- Prefer explicit column names over SELECT *.

Schema:
{schema}

Question: {question}

Failed SQL:
{sql}

Error message:
{error}

Corrected SQL:"""

REVIEW_PROMPT = """The SQLite query below ran without errors, but it returned 0 rows.
Check whether the query really answers the user's question (for example, check string casing, LIKE wildcards, join conditions, or column names in the sample rows).
If the query can be improved to find matching rows, return the improved SQLite query. If the original query is already accurate and the answer is genuinely empty, return the same SQLite query.

Rules:
- SQL dialect: SQLite.
- Return ONLY the SQL query, with no explanation or markdown.
- Use ONLY the tables and columns shown in the schema below.

Schema:
{schema}

Question: {question}

Current SQL:
{sql}

SQL:"""

ANSWER_PROMPT = """You are a helpful data assistant.
Write a short, clear plain-English answer to the user's question based ONLY on the SQL query and the returned rows below.
Do not invent any facts, numbers, or names that are not present in the returned rows.
If no rows were returned, state clearly that no matching records were found.

Question: {question}

SQL used:
{sql}

Columns: {columns}
Rows: {rows}

Answer:"""
