# cli.py

"""Command-line interface for the RAG application."""

import sys
from pathlib import Path
from tqdm import tqdm

from src.indexer import build_index, CORPUS_DIR
from src.models import (
    Chunk,
    MinimalSource,
    MinimalSearchResults,
    StudentSearchResults,
    UnansweredQuestion,
    MinimalAnswer,
    StudentSearchResultsAndAnswer,
    RagDataset,
)
from src.retriever import Retriever
from src.evaluator import eval_dataset, analyze_failures
from src.generator import Generator, reconstruct_chunks


class CLI:
    """
    Index, search, answer and evaluate the vLLM corpus.
    """
    def index(
        self,
        max_chunk_size: int = 2000,
        corpus_dir: str = "data/raw/vllm-0.10.1",
        output_dir: str = "data/processed",
    ) -> None:
        """
        Build and persist the corpus index.
        uv run python -m src index --max_chunk_size 1500
        """
        try:
            build_index(
                max_chunk_size=max_chunk_size,
                corpus_dir=Path(corpus_dir),
                output_dir=Path(output_dir),
            )
        # from None suppresses the original exception traceback
        except (OSError, ValueError, TypeError) as error:
            print(f"Indexing error: {error}")
            raise SystemExit(1) from None  # ends with unsuccesfull exit status

    def search(
        self,
        query: str,
        k: int = 5,
        index_dir: str = "data/processed",
        output_path: str = "data/output/search.json",
    ) -> None:
        """
        Retrieve the top-k relevant sources for 1 question.
        uv run python -m src search "How to configure the OpenAI server?" --k 5
        """
        try:
            retriever = Retriever(Path(index_dir))
            question = UnansweredQuestion(question=query)  # id generation
            # result for 1 question:
            result = retriever.retrieve_question(question, k)
            # complete search output, for one or more questions:
            output = StudentSearchResults(
                search_results=[result],
                k=k,
            )
            # convert json and save as json str (model_dump => dict):
            json_output: str = output.model_dump_json(indent=4)

            path: Path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json_output, encoding="utf-8")

            # print(json_output)
            for source in result.retrieved_sources:
                print(
                    f"{source.file_path} "
                    f"[{source.first_character_index}:"
                    f"{source.last_character_index}]"
                )

        except (OSError, ValueError, TypeError) as error:
            print(f"Search error: {error}", file=sys.stderr)
            raise SystemExit(1) from None  # equivalent sys.exit(1)
            # uv run python -m src search "LoRA adapter" --k 0
            # Search error: Invalid number of requested chunks
            # echo $? -> 1  env variable showing exit status

    def search_dataset(
        self,
        dataset_path: str,
        save_directory: str,
        k: int = 5,
        index_dir: str = "data/processed",
    ) -> None:
        """
        Retrieve relevant sources for all questions in a dataset.
        uv run python -m src search_dataset \
            --dataset_path data/data7s/Unanswered?s/dataset_docs_public.json \
            --k 5 \
            --save_directory data/output/search_results/UnansweredQuestions
        """
        try:
            path = Path(dataset_path)
            dataset = RagDataset.model_validate_json(
                path.read_text(encoding="utf-8")
            )
            if not dataset.rag_questions:
                raise ValueError("Dataset contains no questions")

            # bm25_index, chunks
            retriever = Retriever(Path(index_dir))

            search_results: list[MinimalSearchResults] = []

            # just top-k chunks from retriever for each question:
            for question in tqdm(
                dataset.rag_questions,
                desc="Searching dataset",
                unit="question",
            ):
                result = retriever.retrieve_question(question, k)
                search_results.append(result)

            output = StudentSearchResults(
                search_results=search_results,
                k=k,
            )

            # "data/output/search_results/UnansweredQuestions"
            directory = Path(save_directory)
            directory.mkdir(parents=True, exist_ok=True)
            # directory + dataset_docs_public.json (a file name from
            # "data/datasets/UnansweredQuestions/dataset_docs_public.json")
            output_path = directory / path.name

            output_path.write_text(
                output.model_dump_json(indent=4),
                encoding="utf-8",
            )
            # ls -lh data/output/search_results/UnansweredQuestions/
            print(f"Saved student_search_results to {output_path}")

        except (OSError, ValueError, TypeError) as error:
            print(f"Search dataset error: {error}", file=sys.stderr)
            sys.exit(1)

    def answer(
        self,
        query: str,
        k: int = 5,
        index_dir: str = "data/processed",  # bm25
        output_path: str = "data/output/answer.json",
    ) -> None:
        """
        Answer a single question using retrieved context.
        uv run python -m src answer "How to load a LoRA adapter?" --k 5
        """
        try:
            retriever = Retriever(Path(index_dir))
            question = UnansweredQuestion(question=query)

            # all relevant chunks from search for qwen:
            chunks: list[Chunk] = retriever.search(
                question.question, k
            )

            generator = Generator()
            prompt: str = generator.build_prompt(
                question.question, chunks
            )
            answer: str = generator.generate(prompt)

            sources: list[MinimalSource] = [
                MinimalSource(
                    file_path=chunk.file_path,
                    first_character_index=chunk.first_character_index,
                    last_character_index=chunk.last_character_index,
                )
                for chunk in chunks
            ]

            result = MinimalAnswer(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=sources,
                answer=answer,
            )

            output = StudentSearchResultsAndAnswer(
                search_results=[result],
                k=k,
            )

            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                output.model_dump_json(indent=4),
                encoding="utf-8",
            )

            print(f"\nQuestion: {question.question}")
            print(f"\nAnswer: {answer}")
            print(f"\nSaved answer to {path}")

        except (OSError, ValueError, TypeError, RuntimeError) as error:
            print(f"Answer error: {error}", file=sys.stderr)
            sys.exit(1)

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str,
        corpus_dir: str = str(CORPUS_DIR)
    ) -> None:
        """
        Generate answers for previously retrieved questions.
        input:
          data/output/search_results/Unanswered?s/dataset_docs_public.json
          list[MinimalSearchResults]
              [?_id, ?, retrieved_sources[MinimalSource]]
        output:
          list[MinimalAnswer]
          model: StudentSearchResultsAndAnswer
        data/output/search_results_&_answer/Unanswered?s/data7_docs_public.json
        """
        try:
            path = Path(student_search_results_path)
            student_results = StudentSearchResults.model_validate_json(
                path.read_text(encoding="utf-8")
            )
            if not student_results.search_results:  # MinimalSearchResult
                raise ValueError("No search results available")
            if student_results.k <= 0:
                raise ValueError("Invalid k value")

            generator = Generator()  # init just once, outside the loop
            answers: list[MinimalAnswer] = []

            for result in tqdm(
                student_results.search_results,  # ?_id, ?, sources
                desc="Generating answers",
                unit="question",
            ):
                chunks: list[Chunk] = reconstruct_chunks(
                    result.retrieved_sources,
                    Path(corpus_dir)
                )
                prompt: str = generator.build_prompt(
                    result.question, chunks
                )
                answer: str = generator.generate(prompt)

                answers.append(
                    MinimalAnswer(
                        question_id=result.question_id,
                        question=result.question,
                        retrieved_sources=result.retrieved_sources,
                        answer=answer,
                    )
                )

            output = StudentSearchResultsAndAnswer(
                search_results=answers,
                k=student_results.k,
            )

            directory = Path(save_directory)
            directory.mkdir(parents=True, exist_ok=True)

            output_path = directory / path.name
            output_path.write_text(
                output.model_dump_json(indent=4),
                encoding="utf-8",
            )

            print(
                "Saved student_search_results_and_answer "
                f"to {output_path}"
            )

        except (OSError, ValueError, TypeError, RuntimeError) as error:
            print(f"Answer dataset error: {error}", file=sys.stderr)
            sys.exit(1)

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
        verbose: bool = False,
    ) -> None:
        """
        Evaluate retrieval results against a ground-truth dataset.

        code:
        uv run python -m src evaluate \
        --student_search_results_path \
        data/output/search_results/Unanswered?s/dataset_code_public.json \
        --dataset_path \
        data/datasets/AnsweredQuestions/dataset_code_public.json

        docs:
        uv run python -m src evaluate \
        --student_search_results_path \
        data/output/search_results/Unanswered?s/dataset_docs_public.json \
        --dataset_path \
        data/datasets/AnsweredQuestions/dataset_docs_public.json
        """
        try:
            student_results = StudentSearchResults.model_validate_json(
                Path(student_search_results_path).read_text(
                    encoding="utf-8"
                )
            )

            dataset = RagDataset.model_validate_json(
                Path(dataset_path).read_text(encoding="utf-8")
            )

            metrics: dict[int, float] = eval_dataset(student_results, dataset)

            print("Evaluation Results")
            print("=" * 40)

            for k, recall in metrics.items():
                print(f"Recall@{k}: {recall:.3f} ({recall:.1%})")

            if verbose:
                analyze_failures(student_results, dataset)

        except (OSError, ValueError, TypeError) as error:
            print(f"Evaluation error: {error}", file=sys.stderr)
            sys.exit(1)
