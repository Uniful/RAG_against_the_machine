# cli.py

"""Command-line interface for the RAG application."""

from pathlib import Path
from src.indexer import build_index


class CLI:
    """Index, search, answer and evaluate the vLLM corpus."""

    def index(
        self,
        max_chunk_size: int = 2000,
        corpus_dir: str = "data/raw/vllm-0.10.1",
        output_dir: str = "data/processed",
    ) -> None:
        """Build and persist the corpus index."""
        try:
            build_index(
                max_chunk_size=max_chunk_size,
                corpus_dir=Path(corpus_dir),
                output_dir=Path(output_dir),
            )
        # from None suppresses the original exception traceback
        except (OSError, ValueError) as error:
            print(f"Indexing error: {error}")
            raise SystemExit(1) from None  # ends with unsuccesfull exit status

    def search(self, query: str, k: int = 5) -> None:
        """Retrieve the top-k sources for a single question."""
        print(f"Query: {query}")
        print(f"Number of results: {k}")

    def search_dataset(
        self,
        dataset_path: str,
        save_directory: str,
        k: int = 5,
    ) -> None:
        """Retrieve sources for all questions in a dataset."""
        print(f"Dataset: {dataset_path}")
        print(f"Output directory: {save_directory}")
        print(f"Number of results: {k}")

    def answer(self, query: str, k: int = 5) -> None:
        """Generate an answer using retrieved sources."""
        print(f"Question: {query}")
        print(f"Number of sources: {k}")

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str,
    ) -> None:
        """Generate answers for a dataset of search results."""
        print(f"Search results: {student_search_results_path}")
        print(f"Output directory: {save_directory}")

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """Evaluate retrieval results against ground truth."""
        print(f"Search results: {student_search_results_path}")
        print(f"Ground truth dataset: {dataset_path}")
