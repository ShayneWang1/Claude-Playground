"""LanceDB vector store helpers."""

from __future__ import annotations

from pathlib import Path

import lancedb
from langchain_community.vectorstores import LanceDB
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from rag.config import Settings


def connect_db(uri: Path):
    uri.mkdir(parents=True, exist_ok=True)
    return lancedb.connect(str(uri))


def open_vectorstore(settings: Settings, embeddings: Embeddings) -> VectorStore:
    """Open an existing LanceDB table (run ingest first if missing)."""
    db = connect_db(settings.lancedb_uri)
    if settings.lancedb_table not in set(db.table_names()):
        raise FileNotFoundError(
            f"LanceDB table '{settings.lancedb_table}' not found at {settings.lancedb_uri}. "
            "Run: python scripts/ingest.py"
        )

    table = db.open_table(settings.lancedb_table)
    return LanceDB(
        connection=db,
        embedding=embeddings,
        table=table,
        table_name=settings.lancedb_table,
    )


def build_vectorstore_from_documents(
    documents,
    settings: Settings,
    embeddings: Embeddings,
) -> VectorStore:
    """(Re)build the LanceDB table from chunked documents."""
    db = connect_db(settings.lancedb_uri)
    if settings.lancedb_table in set(db.table_names()):
        db.drop_table(settings.lancedb_table)

    return LanceDB.from_documents(
        documents=documents,
        embedding=embeddings,
        connection=db,
        table_name=settings.lancedb_table,
    )
