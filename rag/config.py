"""Load settings from environment / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Project root: parent of the `rag` package
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str
    claude_model: str
    embedding_model: str
    lancedb_uri: Path
    lancedb_table: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    max_tokens: int
    temperature: float
    data_dir: Path

    def require_api_key(self) -> None:
        if not self.anthropic_api_key or self.anthropic_api_key.startswith("your_"):
            raise ValueError(
                "ANTHROPIC_API_KEY is missing. Copy .env.example to .env and set your key."
            )


def get_settings() -> Settings:
    uri = Path(os.getenv("LANCEDB_URI", "./data/lancedb"))
    if not uri.is_absolute():
        uri = ROOT_DIR / uri

    data_dir = ROOT_DIR / "data" / "sample"

    return Settings(
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
        claude_model=os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514"),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        lancedb_uri=uri,
        lancedb_table=os.getenv("LANCEDB_TABLE", "documents"),
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        top_k=int(os.getenv("TOP_K", "4")),
        max_tokens=int(os.getenv("MAX_TOKENS", "1024")),
        temperature=float(os.getenv("TEMPERATURE", "0.2")),
        data_dir=data_dir,
    )
