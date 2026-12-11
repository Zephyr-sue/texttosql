"""Unit tests for Hybrid RAG (BM25 + Dense/TF-IDF + RRF + FK expansion)."""

from __future__ import annotations

from pathlib import Path

from db import SQLiteDatabase
from schema_index import SchemaIndex

ERP_DB = Path(__file__).resolve().parent.parent / "data" / "enterprise_erp.db"


def test_hybrid_rag_prunes_large_schema() -> None:
    db = SQLiteDatabase(ERP_DB)
    index = SchemaIndex(db=db)

    selected = index.select_tables(
        "Which warehouses have inventory for Edge Server products?",
        k=3,
        use_retrieval=True,
    )

    assert len(selected) < 24
    assert "inventory" in selected
    assert "warehouses" in selected
    assert "products" in selected


def test_hybrid_rag_includes_fk_neighbors_for_finance() -> None:
    db = SQLiteDatabase(ERP_DB)
    index = SchemaIndex(db=db)

    selected = index.select_tables(
        "Show unpaid invoices and their payment methods",
        k=3,
        use_retrieval=True,
    )

    assert "invoices" in selected
    assert "payments" in selected


def test_hybrid_rag_disabled_returns_all_tables() -> None:
    db = SQLiteDatabase(ERP_DB)
    index = SchemaIndex(db=db)

    selected = index.select_tables(
        "Anything",
        k=3,
        use_retrieval=False,
    )

    assert len(selected) == 24
