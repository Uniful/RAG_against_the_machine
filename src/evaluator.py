# evaluator.py

"""Evaluate retrieval quality using recall@k."""

from src.models import (
    MinimalSource,
    AnsweredQuestion,
    RagDataset,
    StudentSearchResults,
)

IOU_THRESHOLD = 0.05


def calculate_iou(
    expected: MinimalSource,
    retrieved: MinimalSource,
) -> float:
    """Calculate intersection over union of two character ranges."""
    start1 = expected.first_character_index
    end1 = expected.last_character_index
    start2 = retrieved.first_character_index
    end2 = retrieved.last_character_index
    # lower end - higher start
    intersection = max(
        0,
        min(end1, end2) - max(start1, start2),
    )
    # addition of two spans - one intersection(so not counted twice)
    union = (end1 - start1) + (end2 - start2) - intersection
    # i / u
    return intersection / union if union > 0 else 0.0


def sources_match(
    expected: MinimalSource,
    retrieved: MinimalSource,
) -> bool:
    """Check whether a retrieved source matches an expected source."""
    return (
        expected.file_path == retrieved.file_path
        and calculate_iou(expected, retrieved) >= IOU_THRESHOLD
    )


def recall_at_k(
    expected_sources: list[MinimalSource],
    retrieved_sources: list[MinimalSource],
    k: int,
) -> float:
    """Calculate recall@k for a single question."""
    if k <= 0:
        raise ValueError("k must be positive")
    if not expected_sources:
        return 0.0
    found: int = 0  # for our example, recall will be 1/2 (0.5)
    for expected in expected_sources:  # [A, B]
        for retrieved in retrieved_sources[:k]:  # [A1, A2, A3, X, Y]
            if sources_match(expected, retrieved):
                found += 1
                break  # A is found, we can not count another A
    return found / len(expected_sources)


def eval_dataset(
    student_results: StudentSearchResults,
    dataset: RagDataset,
    k_values: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[int, float]:
    """
    Calculate average recall@k across the dataset.
    Investigate unsuccessful questions:
    	evaluate ... --verbose
    Save unsuccessful questions to a file
        evaluate ... --verbose > docs_failures.txt
    """
    if not k_values or any(k <= 0 for k in k_values):
        raise ValueError("Invalid k values")

    # from student_results.search_results:
    # [MinimalSearchResults(question_id="q1", ...),]
    # to:   {"q1": [source1, source2, source3],...}
    retrieved_by_id: dict[str, list[MinimalSource]] = {
        result.question_id: result.retrieved_sources
        for result in student_results.search_results
    }
    # initiate all k values with 0.0
    # totals = {1: 0.0, 3: 0.0, 5: 0.0, 10: 0.0,}
    totals: dict[int, float] = {
        k: 0.0 for k in k_values
    }

    evaluated = 0
    for question in dataset.rag_questions:
        if not isinstance(question, AnsweredQuestion):
            raise ValueError("Ground truth must contain answered questions")
        # skipping ground=truth ? without sources
        if not question.sources:
            continue
        # If the question ID exists, return its retrieved sources
        # Otherwise, return an empty list.
        retrieved = retrieved_by_id.get(
            question.question_id, []
        )

        for k in k_values:
            # with our dataset of answered q, k will be 1 or 0
            totals[k] += recall_at_k(
                question.sources,  # only one to compare
                retrieved,  # 1, 3, 5 or 10 chunks
                k,  # nb of chunks inspected
            )
        evaluated += 1

    if evaluated == 0:
        raise ValueError("No questions available for evaluation")

    # fiction values for understanding:
    # totals = {
    #     k: total,
    #     1: 1.0,
    #     3: 2.0,
    #     5: 3.0,
    #     10: 4.0,
    # }
    # evaluated = 5

    metrics: dict[int, float] = {}
    for k, total in totals.items():
        metrics[k] = total / evaluated
    return metrics


def analyze_failures(
    student_results: StudentSearchResults,
    dataset: RagDataset,
    k: int = 5,
) -> None:
    """Report questions with incomplete retrieval."""

    retrieved_by_id: dict[str, list[MinimalSource]] = {
        result.question_id: result.retrieved_sources
        for result in student_results.search_results
    }

    failed = 0

    for question in dataset.rag_questions:
        if not isinstance(question, AnsweredQuestion):
            raise ValueError("Ground truth must contain answered questions")

        if not question.sources:
            continue

        retrieved = retrieved_by_id.get(question.question_id, [])

        recall = recall_at_k(question.sources, retrieved, k)

        if recall == 1.0:
            continue

        failed += 1

        print(f"\nFailure #{failed}")
        print("=" * 60)
        print(f"Question: {question.question}")
        print(f"Question ID: {question.question_id}")
        print(f"Recall@{k}: {recall:.1%}")

        print("\nExpected sources:")

        for source in question.sources:
            print(f"  {source.file_path}")
            print(
                f"  Characters: {source.first_character_index}"
                f" - {source.last_character_index}"
            )

        print("\nRetrieved sources:")

        for rank, source in enumerate(retrieved[:k], start=1):
            print(f"  {rank}. {source.file_path}")
            print(
                f"     Characters: {source.first_character_index}"
                f" - {source.last_character_index}"
            )

    print(f"\nTotal unsuccessful questions: {failed}")
