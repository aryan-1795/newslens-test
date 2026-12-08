#!/usr/bin/env python3
"""Embed text documents and print the L2 magnitude of each embedding."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def collect_files(inputs: list[Path], recursive: bool) -> list[Path]:
    """Expand files and directories into a sorted list of text files."""
    files: list[Path] = []
    for path in inputs:
        if not path.exists():
            raise FileNotFoundError(f"Input path does not exist: {path}")
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            pattern = "**/*.txt" if recursive else "*.txt"
            files.extend(candidate for candidate in path.glob(pattern) if candidate.is_file())
        else:
            raise ValueError(f"Input is not a regular file or directory: {path}")

    # Keep the output stable and avoid processing a file twice if paths overlap.
    return sorted(set(files), key=lambda item: str(item.resolve()).casefold())


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create sentence-transformer embeddings and report their L2 magnitudes."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Text file(s) or directory/directories containing .txt files.",
    )
    parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence-Transformers model name or local model path.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search directories recursively for .txt files.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Indent the JSON output for readability.",
    )
    args = parser.parse_args()

    try:
        files = collect_files(args.inputs, args.recursive)
        if not files:
            parser.error("No text files found in the supplied inputs.")

        # Import after argument parsing so --help works without optional packages.
        try:
            from sentence_transformers import SentenceTransformer
            from sentence_transformers.sentence_transformer.modules import Normalize
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency. Install it with: pip install -r requirements.txt"
            ) from exc

        documents = [path.read_text(encoding="utf-8") for path in files]
        model = SentenceTransformer(args.model)
        # Some Sentence-Transformers models include a Normalize module in their
        # saved pipeline. Remove it so encode() returns the pre-normalized vectors.
        for index in reversed(range(len(model))):
            if isinstance(model[index], Normalize):
                model.pop(index)

        # Also disable encode()'s optional normalization explicitly.
        embeddings = model.encode(documents, normalize_embeddings=False)

        results = []
        for path, vector in zip(files, embeddings):
            magnitude = math.sqrt(sum(float(value) ** 2 for value in vector))
            results.append({"file": str(path), "magnitude": magnitude})

        print(json.dumps(results, indent=2 if args.pretty else None, ensure_ascii=False))
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
