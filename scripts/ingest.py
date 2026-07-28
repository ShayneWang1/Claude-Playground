#!/usr/bin/env python3
"""Ingest local documents into LanceDB.

Usage:
  python scripts/ingest.py
  python scripts/ingest.py --source ./data/sample
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python scripts/ingest.py` without installing the package
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.ingest import ingest


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into LanceDB")
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Directory of .txt / .md files (default: data/sample)",
    )
    args = parser.parse_args()

    n = ingest(args.source)
    print(f"Ingested {n} chunks into LanceDB.")


if __name__ == "__main__":
    main()
