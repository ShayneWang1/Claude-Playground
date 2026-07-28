"""Load documents from disk, chunk, and write embeddings to LanceDB."""

from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config import Settings, get_settings
from rag.embeddings import build_embeddings
from rag.vectorstore import build_vectorstore_from_documents


SUPPORTED_GLOBS = ("**/*.txt", "**/*.md")


def load_documents(source_dir: Path) -> list[Document]:
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    docs: list[Document] = []
    for pattern in SUPPORTED_GLOBS:
        loader = DirectoryLoader(
            str(source_dir),
            glob=pattern,
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
            show_progress=False,
            use_multithreading=False,
        )
        docs.extend(loader.load())

    if not docs:
        raise ValueError(
            f"No .txt / .md files found under {source_dir}. "
            "Add documents and retry."
        )
    return docs


def split_documents(documents: list[Document], settings: Settings) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def ingest(source_dir: Path | None = None) -> int:
    """Ingest documents into LanceDB. Returns number of chunks written."""
    settings = get_settings()
    path = source_dir or settings.data_dir
    documents = load_documents(path)
    chunks = split_documents(documents, settings)
    embeddings = build_embeddings(settings)
    build_vectorstore_from_documents(chunks, settings, embeddings)
    return len(chunks)
