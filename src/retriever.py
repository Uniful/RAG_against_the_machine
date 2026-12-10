# retriever.py

"""Retrieve relevant chunks using a persisted BM25 index."""

import json
from pathlib import Path
from typing import Any

import bm25s

from src.models import Chunk
from src.tokenizer import tokenize


class Retriever:
    """
    Load and search a persisted BM25 index.
    """
    def __init__(self, index_dir: Path) -> None:
        """
        Load the BM25 index and its associated chunks.
        """
        # retrieving from output file data/processed/chunks.json
        chunks_path: Path = index_dir / "chunks.json"
        if not chunks_path.is_file():
            raise FileNotFoundError(
                "Chunks not found. Run indexing first."
            )

        self.index: bm25s.BM25 = bm25s.BM25.load(
            str(index_dir / "bm25_index")
        )

        with chunks_path.open("r", encoding="utf-8") as file:
            chunks_data: list[dict[str, Any]] = json.load(file)
        self.chunks: list[Chunk] = [
            Chunk.model_validate(chunk)
            for chunk in chunks_data
        ]

    def search(self, query: str, k: int) -> list[Chunk]:
        """
        Return the k most relevant chunks.
        retriever = Retriever(Path("data/processed"))
        retriever.search("How to load a model?", 3)
        """
        if not 1 <= k <= len(self.chunks):
            raise ValueError("Invalid nb of requested chunks")
        query_tokens: list[str] = tokenize(query)
        if not query_tokens:
            raise ValueError("Question contains no searchable tokens")
        results, scores = self.index.retrieve(
            [query_tokens],
            k=k
        )
        # e.g. results = [[42, 17, 103]]  id of chunks
        #      scores = [[8.52, 6.31, 4.12]]  scores of chunks
        return [
            self.chunks[int(chunk_id)]
            for chunk_id in results[0]
        ]
