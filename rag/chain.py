"""RAG chain: retrieve from LanceDB, answer with Claude."""

from __future__ import annotations

from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from rag.config import Settings, get_settings
from rag.embeddings import build_embeddings
from rag.vectorstore import open_vectorstore

SYSTEM_PROMPT = """你是一个严谨的问答助手。请仅根据提供的上下文回答用户问题。
如果上下文不足以回答，请明确说不知道，不要编造。
回答使用与用户相同的语言。在相关时简要引用上下文中的来源路径。"""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            "上下文：\n{context}\n\n问题：{question}",
        ),
    ]
)


def format_docs(docs: list[Document]) -> str:
    parts: list[str] = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        parts.append(f"[{i}] 来源: {source}\n{doc.page_content}")
    return "\n\n---\n\n".join(parts) if parts else "(无相关上下文)"


def build_llm(settings: Settings) -> ChatAnthropic:
    settings.require_api_key()
    return ChatAnthropic(
        model=settings.claude_model,
        api_key=settings.anthropic_api_key,
        max_tokens=settings.max_tokens,
        temperature=settings.temperature,
    )


def build_rag_chain(settings: Settings | None = None) -> tuple[Runnable, Any]:
    """Return (chain, retriever). Chain input: question string → answer string."""
    settings = settings or get_settings()
    embeddings = build_embeddings(settings)
    vectorstore = open_vectorstore(settings, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": settings.top_k})
    llm = build_llm(settings)

    chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | PROMPT
        | llm
        | StrOutputParser()
    )
    return chain, retriever


def ask(question: str, settings: Settings | None = None) -> dict[str, Any]:
    """Run one RAG query; return answer + retrieved sources (single retrieval)."""
    settings = settings or get_settings()
    embeddings = build_embeddings(settings)
    vectorstore = open_vectorstore(settings, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": settings.top_k})
    llm = build_llm(settings)

    docs: list[Document] = retriever.invoke(question)
    answer = (PROMPT | llm | StrOutputParser()).invoke(
        {"context": format_docs(docs), "question": question}
    )
    return {
        "answer": answer,
        "sources": [
            {
                "source": d.metadata.get("source", "unknown"),
                "preview": d.page_content[:200],
            }
            for d in docs
        ],
    }
