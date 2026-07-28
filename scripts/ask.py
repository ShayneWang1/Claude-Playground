#!/usr/bin/env python3
"""Ask a question against the LanceDB-backed RAG index.

Usage:
  python scripts/ask.py "什么是 RAG？"
  python scripts/ask.py --interactive
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.chain import ask


def print_result(result: dict) -> None:
    print("\n=== Answer ===")
    print(result["answer"])
    if result.get("sources"):
        print("\n=== Sources ===")
        for i, src in enumerate(result["sources"], start=1):
            print(f"{i}. {src['source']}")
            preview = src["preview"].replace("\n", " ")
            print(f"   {preview}...")


def interactive() -> None:
    print("RAG interactive mode. Type 'exit' or 'quit' to leave.\n")
    while True:
        try:
            question = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break
        print_result(ask(question))
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the RAG index with Claude")
    parser.add_argument("question", nargs="?", help="One-shot question")
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Start an interactive Q&A loop",
    )
    args = parser.parse_args()

    if args.interactive or not args.question:
        if not args.question and not args.interactive:
            parser.print_help()
            print("\nTip: pass a question or use --interactive")
            sys.exit(1)
        interactive()
        return

    result = ask(args.question)
    print_result(result)


if __name__ == "__main__":
    main()
