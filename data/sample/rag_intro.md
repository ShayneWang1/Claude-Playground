# RAG Q&A — Sample Knowledge Base

## What is RAG?

Retrieval-Augmented Generation (RAG) combines document retrieval with a large language model.
Instead of relying only on the model's training data, the system first searches a knowledge base
for relevant passages, then asks the LLM to answer using those passages as context.

## Why LanceDB?

LanceDB is an embedded vector database. It stores vectors on local disk, needs no separate
server process, and is a good fit for lightweight prototypes and single-machine apps.

## Stack in this project

- **Orchestration**: LangChain (document loading, chunking, retrieval chain)
- **LLM**: Anthropic Claude API via `langchain-anthropic`
- **Embeddings**: local HuggingFace `sentence-transformers` (Anthropic has no embedding API)
- **Vector store**: LanceDB via `langchain-community`

## How to use

1. Put `.txt` or `.md` files under `data/sample/` (or another folder).
2. Run `python scripts/ingest.py` to chunk and index them.
3. Run `python scripts/ask.py "your question"` to query with Claude.
