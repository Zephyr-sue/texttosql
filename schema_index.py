"""Lightweight table retrieval using FAISS + local embeddings with a pure-Python fallback."""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from typing import Any

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from db import SQLiteDatabase, get_default_db

load_dotenv()

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class LocalEmbeddings(Embeddings):
    """Minimal LangChain Embeddings wrapper around SentenceTransformer (no API key needed)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode([text], normalize_embeddings=True)[0]
        return vector.tolist()


def _tokenize(text: str) -> list[str]:
    """Split CamelCase and snake_case text into lowercase tokens."""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return _TOKEN_RE.findall(spaced.lower())


class _PurePythonTFIDFIndex:
    """Zero-dependency TF-IDF cosine similarity fallback when native DLLs are blocked."""

    def __init__(self, docs: list[Document]) -> None:
        self.docs = docs
        doc_tokens = [_tokenize(d.page_content) for d in docs]
        n_docs = len(docs)
        df: Counter[str] = Counter()
        for tokens in doc_tokens:
            df.update(set(tokens))
        self._idf = {
            term: math.log((1 + n_docs) / (1 + freq)) + 1.0
            for term, freq in df.items()
        }
        self._doc_vecs = [self._to_vec(tokens) for tokens in doc_tokens]

    def _to_vec(self, tokens: list[str]) -> dict[str, float]:
        tf = Counter(tokens)
        vec = {t: count * self._idf.get(t, 1.0) for t, count in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def similarity_search(self, query: str, k: int = 5) -> list[Document]:
        q_vec = self._to_vec(_tokenize(query))
        scored: list[tuple[float, int, Document]] = []
        for idx, (doc, d_vec) in enumerate(zip(self.docs, self._doc_vecs)):
            score = sum(q_val * d_vec.get(term, 0.0) for term, q_val in q_vec.items())
            scored.append((score, idx, doc))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [doc for _, _, doc in scored[:k]]


class _PurePythonBM25Index:
    """Zero-dependency Okapi BM25 lexical retriever for exact table/column matching."""

    def __init__(self, docs: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self._doc_tokens = [_tokenize(d.page_content) for d in docs]
        self._doc_tf = [Counter(tokens) for tokens in self._doc_tokens]
        n_docs = len(docs)
        self._avgdl = (
            sum(len(t) for t in self._doc_tokens) / n_docs if n_docs else 1.0
        )
        df: Counter[str] = Counter()
        for tokens in self._doc_tokens:
            df.update(set(tokens))
        self._idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def similarity_search(self, query: str, k: int = 5) -> list[Document]:
        q_tokens = _tokenize(query)
        scored: list[tuple[float, int, Document]] = []
        for idx, (doc, tf, tokens) in enumerate(
            zip(self.docs, self._doc_tf, self._doc_tokens)
        ):
            dl = len(tokens)
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                freq = tf[term]
                idf = self._idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                score += idf * (freq * (self.k1 + 1.0)) / (denom or 1.0)
            scored.append((score, idx, doc))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [doc for _, _, doc in scored[:k]]


def _reciprocal_rank_fusion(
    ranked_lists: list[list[Document]], k: int, rrf_k: int = 60
) -> list[str]:
    """Merge multiple ranked document lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    for docs in ranked_lists:
        for rank, doc in enumerate(docs):
            table = doc.metadata["table"]
            scores[table] = scores.get(table, 0.0) + 1.0 / (rrf_k + rank + 1)
    ordered = sorted(scores.items(), key=lambda item: -item[1])
    return [table for table, _ in ordered[:k]]


class SchemaIndex:
    """Hybrid RAG index (Dense/TF-IDF + BM25 via RRF) with 1-hop FK expansion."""

    def __init__(
        self,
        db: SQLiteDatabase | None = None,
        embedding_model: str | None = None,
    ) -> None:
        self.db = db or get_default_db()
        self.embedding_model = embedding_model or os.getenv(
            "EMBEDDING_MODEL", "all-MiniLM-L6-v2"
        )
        self._table_names = self.db.get_table_names()
        self._fk_graph = self.db.get_foreign_keys()
        self._vectorstore: Any | None = None
        self._bm25: _PurePythonBM25Index | None = None

    def _build_documents(self) -> list[Document]:
        """Create one short text document per table: name, description, and columns."""
        docs: list[Document] = []
        for table in self._table_names:
            columns = self.db.get_table_columns(table)
            desc_info: dict[str, Any] = self.db.descriptions.get(table, {})
            table_desc = (
                desc_info.get("description", "")
                if isinstance(desc_info, dict)
                else ""
            )
            col_descs = (
                desc_info.get("columns", {}) if isinstance(desc_info, dict) else {}
            )

            col_parts = []
            for col in columns:
                c_desc = col_descs.get(col)
                col_parts.append(f"{col} ({c_desc})" if c_desc else col)

            text = f"Table: {table}\n"
            if table_desc:
                text += f"Description: {table_desc}\n"
            text += f"Columns: {', '.join(col_parts)}"

            docs.append(Document(page_content=text, metadata={"table": table}))
        return docs

    def _ensure_index(self) -> tuple[Any, _PurePythonBM25Index]:
        """Build the Dense/TF-IDF and BM25 indexes lazily."""
        if self._vectorstore is None or self._bm25 is None:
            docs = self._build_documents()
            self._bm25 = _PurePythonBM25Index(docs)
            try:
                from langchain_community.vectorstores import FAISS

                embeddings = LocalEmbeddings(self.embedding_model)
                self._vectorstore = FAISS.from_documents(docs, embeddings)
            except (ImportError, OSError):
                # Fallback if Windows Application Control blocks numpy/torch/faiss DLLs
                self._vectorstore = _PurePythonTFIDFIndex(docs)
        return self._vectorstore, self._bm25

    def select_tables(
        self,
        question: str,
        k: int = 5,
        use_retrieval: bool | None = None,
    ) -> list[str]:
        """Return relevant table names for `question` using Hybrid RAG + FK expansion.

        When the database has 8 or fewer tables, or when retrieval is disabled,
        all tables are returned.
        """
        if use_retrieval is None:
            flag = os.getenv("USE_TABLE_RETRIEVAL", "true").strip().lower()
            use_retrieval = flag in {"1", "true", "yes", "on"}

        if not use_retrieval or len(self._table_names) <= 8:
            return list(self._table_names)

        store, bm25 = self._ensure_index()
        candidate_k = min(max(k * 2, k), len(self._table_names))
        dense_results = store.similarity_search(question, k=candidate_k)
        bm25_results = bm25.similarity_search(question, k=candidate_k)
        selected = set(_reciprocal_rank_fusion([dense_results, bm25_results], k=k))

        # Include tables directly linked by foreign keys so joins have full context
        with_neighbors = set(selected)
        for tbl in selected:
            with_neighbors.update(self._fk_graph.get(tbl, set()))

        # Preserve deterministic table order
        return [t for t in self._table_names if t in with_neighbors]


_default_index: SchemaIndex | None = None


def select_tables(
    question: str,
    k: int = 5,
    use_retrieval: bool | None = None,
) -> list[str]:
    """Convenience wrapper around the default SchemaIndex."""
    global _default_index
    if _default_index is None:
        _default_index = SchemaIndex()
    return _default_index.select_tables(
        question=question, k=k, use_retrieval=use_retrieval
    )
