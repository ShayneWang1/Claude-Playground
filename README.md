# Claude-Playground

Python playground for Claude API demos and a lightweight **RAG** stack.

## Projects

| Path | Description |
|------|-------------|
| `chat_app.py` | Multi-turn Claude chat manager |
| `system_prompt_demo.py` | System prompt demo |
| `token_counter.py` | Token usage helper |
| `rag/` | LangChain + Claude + LanceDB RAG package |
| `scripts/` | CLI entrypoints for ingest / ask |

## RAG quick start

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY
```

### 3. Add documents

Put `.txt` / `.md` files in `data/sample/` (sample docs are already included).

### 4. Ingest → LanceDB

```bash
python scripts/ingest.py
# or: python scripts/ingest.py --source /path/to/docs
```

### 5. Ask questions

```bash
python scripts/ask.py "什么是 RAG？"
python scripts/ask.py --interactive
```

## Architecture

```
data/sample/*.md|*.txt
        │
        ▼
  scripts/ingest.py
        │  load → split → embed (sentence-transformers)
        ▼
   LanceDB (./data/lancedb)
        │
        ▼
  scripts/ask.py  →  retrieve top-k  →  Claude (langchain-anthropic)
```

| Layer | Choice | Why |
|-------|--------|-----|
| Orchestration | LangChain | Clear load / split / retrieve / generate pipeline |
| LLM | Claude API | Strong reasoning & Chinese support |
| Embeddings | `all-MiniLM-L6-v2` (local) | Anthropic has no embedding API; local model keeps deps light |
| Vector DB | LanceDB | Embedded, no server, smallest ops footprint |

## Layout

```
.
├── .env.example          # API key & RAG settings template
├── requirements.txt
├── data/
│   └── sample/           # Documents to index
├── rag/
│   ├── config.py         # Settings from .env
│   ├── embeddings.py     # HuggingFace embeddings
│   ├── vectorstore.py    # LanceDB helpers
│   ├── ingest.py         # Load + chunk + index
│   └── chain.py          # Retrieve + Claude answer
└── scripts/
    ├── ingest.py
    └── ask.py
```

## About

- Goal: AI Field Data Engineer (FDE)
- Stack: Python, LLM / RAG
