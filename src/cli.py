# cli.py

class CLI:

    def index(self, max_chunk_size: int = 2000):
        passprint(max_chunk_size)

    def search(self, query: str, k: int = 5):
        print(query, k)

    def search_dataset(
        self,
        dataset_path: str,
        save_directory: str,
        k: int = 5
    ):
        pass

    def answer(self, query: str, k: int = 5):
        pass

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str
    ):
        pass

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str
    ):
        pass