# retriever.py

"""Retrieve relevant chunks using a persisted BM25 index."""

import json
from pathlib import Path
from typing import Any
import numpy as np
from numpy.typing import NDArray

import bm25s

from src.tokenizer import tokenize
from src.models import (
    Chunk,
    MinimalSource,
    MinimalSearchResults,
    UnansweredQuestion,
)


class Retriever:
    """Load and search a persisted BM25 index.

    Retrieve ranked source chunks using lexical similarity
    between a query and the indexed corpus.

    Attributes:
        index: Loaded BM25 index used for relevance scoring.
        chunks: Indexed source chunks stored in BM25 document order.
    """
    def __init__(self, index_dir: Path) -> None:
        """
        Load the BM25 index and its associated chunks.
        Args:
            index_dir: Directory containing bm25_index and chunks.json.

        Raises:
            FileNotFoundError: If required index files are missing.
            OSError: If an index file cannot be read.
            ValueError: If the stored JSON or chunk data is invalid.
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
        Tokenize the query using the same tokenizer as the indexer,
        rank indexed chunks using BM25 scores, and map the returned
        document IDs to their corresponding Chunk objects.

        Args:
            query: Natural-language question or search query.
            k: Number of chunks to retrieve.

        Returns:
            List of retrieved chunks ordered by decreasing relevance score.

        Raises:
            TypeError: If k is not an integer.
            ValueError: If k is outside the valid range, the query is
                invalid, no searchable tokens are found, or all retrieved
                scores are zero or negative.
        """
        if type(k) is not int:
            raise TypeError("k must be an integer")
        if not 1 <= k <= len(self.chunks):
            raise ValueError("Invalid nb of requested chunks")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Invalid question")
        query_tokens: list[str] = tokenize(query)
        if not query_tokens:
            raise ValueError("Question contains no searchable tokens")
        # index.retrieve return tuple containing two NumPy arrays
        # is tuple (results, scores)
        # BM25S uses NumPy arrays
        results: NDArray[np.integer[Any]]
        scores: NDArray[np.floating[Any]]
        results, scores = self.index.retrieve(
            [query_tokens],
            k=k
        )
        # print(results)
        # print(scores)
        # for one question only one list: results[0]
        # e.g. results = [[42, 17, 103]]  id of chunks
        #      scores = [[8.52, 6.31, 4.12]]  scores of chunks
        if not any(score > 0 for score in scores[0]):
            raise ValueError("No relevant sources found")

        # self.chunks contains all chunks from our indexed vLLM corpus.
        # make a list of Chunk(s) only with the ids in results[0]
        # retrieve and return Chunks according to its chunk_id
        relevant_chunks: list[Chunk] = []
        for chunk_id in results[0]:
            chunk: Chunk = self.chunks[int(chunk_id)]
            relevant_chunks.append(chunk)
        return relevant_chunks
        # return [
        #     self.chunks[int(chunk_id)]  # converting numpy.int32 to int
        #     for chunk_id in results[0]
        # ]

    def retrieve_question(
        self,
        question: UnansweredQuestion,
        k: int,
    ) -> MinimalSearchResults:
        """
        Retrieve relevant sources for a question.
        Convert retrieved Chunk objects into MinimalSource objects,
        excluding the chunk text from the structured search results.

        Args:
            question: Question containing its identifier and query text.
            k: Number of sources to retrieve.

        Returns:
            Structured search results containing the question identifier,
            question text, and ranked source locations.

        Raises:
            TypeError: If k is not an integer.
            ValueError: If k or the query is invalid, or no relevant
                sources are found.
        """
        chunks: list[Chunk] = self.search(question.question, k)
        # convert CHunk into MinimalSource, exclude text attribute
        # list of inherited parts MinimalSource from list[Chunk]:
        sources: list[MinimalSource] = [
            MinimalSource(
                file_path=chunk.file_path,
                first_character_index=chunk.first_character_index,
                last_character_index=chunk.last_character_index,
            )
            for chunk in chunks
        ]

        return MinimalSearchResults(
            question_id=question.question_id,
            question=question.question,
            retrieved_sources=sources,
        )
