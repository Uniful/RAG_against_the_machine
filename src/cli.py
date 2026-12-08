# cli.py

"""Command-line interface for the RAG application."""


class CLI:
    """Index, search, answer and evaluate the vLLM corpus."""

    def index(self, max_chunk_size: int = 2000) -> None:
        """Build and persist the corpus index."""
        if not 1 <= max_chunk_size <= 2000:
            print("Error: chunk size must be between 1 and 2000.")
            return
        # if not query.strip():
        #     print("Error: query must not be empty.")
        #     return
        # if k <= 0:
        #     print("Error: k must be greater than zero.")
        #     return
        print("Indexing corpus")
        print(f"Maximum chunk size: {max_chunk_size}")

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
