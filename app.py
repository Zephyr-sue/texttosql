"""Streamlit web interface for the Natural-Language Database Assistant."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from agent import answer
from db import SQLiteDatabase
from llm import LLMConfigError
from schema_index import SchemaIndex

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DB_EXTENSIONS = ("*.db", "*.sqlite", "*.sqlite3")


def _discover_databases() -> list[Path]:
    """Find all SQLite database files in data/ plus the configured DB_PATH."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    found: dict[Path, None] = {}

    env_db = os.getenv("DB_PATH", "data/chinook.db").strip()
    env_path = Path(env_db)
    if not env_path.is_absolute():
        env_path = PROJECT_ROOT / env_path
    if env_path.exists():
        found[env_path.resolve()] = None

    for pattern in DB_EXTENSIONS:
        for path in sorted(DATA_DIR.glob(pattern)):
            found[path.resolve()] = None

    return list(found.keys())


@st.cache_resource
def _get_db_and_index(db_path_str: str) -> tuple[SQLiteDatabase, SchemaIndex]:
    """Cache the SQLiteDatabase and SchemaIndex per selected database path."""
    database = SQLiteDatabase(db_path=db_path_str)
    index = SchemaIndex(db=database)
    return database, index


st.set_page_config(page_title="Text-to-SQL Assistant", page_icon="🗄️", layout="wide")
st.title("Natural-Language Database Assistant")

if "history" not in st.session_state:
    st.session_state["history"] = []

# Sidebar configuration
with st.sidebar:
    st.header("Database")

    uploaded_db = st.file_uploader(
        "Add a SQLite database (.db / .sqlite)",
        type=["db", "sqlite", "sqlite3"],
    )
    if uploaded_db is not None:
        save_path = (DATA_DIR / Path(uploaded_db.name).name).resolve()
        if not save_path.exists() or save_path.read_bytes() != uploaded_db.getvalue():
            save_path.write_bytes(uploaded_db.getvalue())
            _get_db_and_index.clear()
        st.session_state["selected_db_path"] = str(save_path)
        st.success(f"Loaded `{save_path.name}`")

    db_paths = _discover_databases()
    if not db_paths:
        st.error("No SQLite databases found in `data/`. Upload one above or run `scripts/download_sample_db.py`.")
        st.stop()

    db_labels = {str(p): p.name for p in db_paths}
    default_db_str = st.session_state.get("selected_db_path", str(db_paths[0]))
    if default_db_str not in db_labels:
        default_db_str = str(db_paths[0])

    selected_db_str = st.selectbox(
        "Select database to query",
        options=list(db_labels.keys()),
        index=list(db_labels.keys()).index(default_db_str),
        format_func=lambda p: db_labels[p],
    )
    st.session_state["selected_db_path"] = selected_db_str

    db, schema_index = _get_db_and_index(selected_db_str)
    table_names = db.get_table_names()

    with st.expander(f"Tables in {db.db_path.name} ({len(table_names)})", expanded=False):
        for tbl in table_names:
            st.markdown(f"- `{tbl}`")

    st.divider()
    st.header("Settings")
    default_provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    providers = ["gemini", "groq", "ollama"]
    default_idx = providers.index(default_provider) if default_provider in providers else 0
    provider = st.selectbox("LLM Provider", providers, index=default_idx)

    default_retrieval = os.getenv("USE_TABLE_RETRIEVAL", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    use_retrieval = st.toggle("Use Table Retrieval (RAG)", value=default_retrieval)

    if st.button("Clear History"):
        st.session_state["history"] = []
        st.rerun()

st.caption(
    f"Connected database: `{db.db_path.name}` — "
    f"{len(table_names)} tables, read-only"
)

question = st.text_input(
    "Ask a question about the selected database:",
    placeholder="e.g., Which 5 customers spent the most in total?",
)

if st.button("Run Query", type="primary") and question.strip():
    with st.spinner(f"Querying {db.db_path.name} with {provider}..."):
        try:
            result = answer(
                question=question.strip(),
                provider=provider,
                use_retrieval=use_retrieval,
                db=db,
                index=schema_index,
            )
            result["db_name"] = db.db_path.name
            st.session_state["history"].insert(0, result)
        except LLMConfigError as exc:
            st.error(f"Configuration error: {exc}")
        except Exception as exc:
            st.error(f"Unexpected error: {exc}")


def _render_markdown_table(columns: list[str], rows: list[tuple[Any, ...]]) -> None:
    """Render query results as a Markdown table without importing pandas/pyarrow."""
    def _esc(val: Any) -> str:
        text = "" if val is None else str(val)
        return text.replace("|", "\\|").replace("\n", " ")

    header = "| " + " | ".join(_esc(c) for c in columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(_esc(v) for v in row) + " |" for row in rows]
    st.markdown("\n".join([header, sep, *body]))


# Render recent history (most recent first)
for idx, item in enumerate(st.session_state["history"][:10]):
    st.divider()
    db_badge = f" `[{item.get('db_name', db.db_path.name)}]`"
    st.subheader(f"Q: {item['question']}{db_badge}")
    st.write(item["summary"])

    if item["columns"] and item["rows"]:
        _render_markdown_table(item["columns"], item["rows"])
    elif item["success"]:
        st.info("Query executed successfully and returned 0 rows.")

    with st.expander(
        f"SQL & Agent Trace ({item['attempts']} attempt(s))", expanded=(idx == 0)
    ):
        st.markdown(f"**Selected tables:** `{', '.join(item['tables'])}`")
        if item["sql"]:
            st.code(item["sql"], language="sql")
        for step in item["trace"]:
            status = step["status"]
            attempt_no = step["attempt"]
            if status == "success":
                st.success(f"Attempt {attempt_no}: {status} ({step.get('row_count', 0)} rows)")
            else:
                st.warning(f"Attempt {attempt_no}: {status} — {step.get('error')}")
                if step.get("sql"):
                    st.code(step["sql"], language="sql")
