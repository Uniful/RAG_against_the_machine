# evaluator.py

"""Evaluate retrieval quality using recall@k and source ovelap."""

from src.models import (
    MinimalSource,
    AnsweredQuestion,
    RagDataset,
    StudentSearchResults,
)

IOU_THRESHOLD: float = 0.05


def calculate_iou(
    expected: MinimalSource,
    retrieved: MinimalSource,
) -> float:
    """
    Calculate intersection over union of two character ranges.
    Treat character ranges as half-open intervals. Return zero
    when the union has no positive length.

    Args:
        expected: Ground-truth source location.
        retrieved: Retrieved source location.

    Returns:
        Ratio of the intersection length to the union length,
        between 0.0 and 1.0 for valid character ranges.
    """
    start1: int = expected.first_character_index
    end1: int = expected.last_character_index
    start2: int = retrieved.first_character_index
    end2: int = retrieved.last_character_index
    # lower end - higher start
    intersection: int = max(
        0,
        min(end1, end2) - max(start1, start2),
    )
    # addition of two spans - one intersection(so not counted twice)
    union: int = (end1 - start1) + (end2 - start2) - intersection
    # i / u
    return intersection / union if union > 0 else 0.0


def sources_match(
    expected: MinimalSource,
    retrieved: MinimalSource,
) -> bool:
    """
    Determine whether a retrieved source matches an expected source.
    Require identical file paths and an intersection over union
    greater than or equal to IOU_THRESHOLD.

    Args:
        expected: Ground-truth source location.
        retrieved: Retrieved source location.

    Returns:
        True if the source locations match, otherwise False.
    """
    return (
        expected.file_path == retrieved.file_path
        and calculate_iou(expected, retrieved) >= IOU_THRESHOLD
    )


def recall_at_k(
    expected_sources: list[MinimalSource],
    retrieved_sources: list[MinimalSource],
    k: int,
) -> float:
    """
    Calculate recall@k for a single question.
    Count each expected source at most once if it matches any
    of the first k retrieved sources.

    Args:
        expected_sources: Ground-truth source locations.
        retrieved_sources: Retrieved sources ranked by relevance.
        k: Maximum number of retrieved sources to inspect.

    Returns:
        Fraction of expected sources successfully retrieved,
        or 0.0 if no expected sources are provided.

    Raises:
        ValueError: If k is not positive.
    """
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
      evaluate ... --verbose > docs_failures.
    Match questions by their identifiers and calculate the mean
    recall for each requested k value. Skip questions without
    expected sources and treat missing retrieval results as empty.

    Args:
        student_results: Structured retrieval results.
        dataset: Dataset containing ground-truth questions and sources.
        k_values: Retrieval cutoffs at which recall is calculated.

    Returns:
        Dictionary mapping each k value to its average recall.

    Raises:
        ValueError: If k_values is empty or contains nonpositive
            values, the dataset contains unanswered questions,
            or no questions are available for evaluation.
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

    evaluated: int = 0
    for question in dataset.rag_questions:
        if not isinstance(question, AnsweredQuestion):
            raise ValueError("Ground truth must contain answered questions")
        # skipping ground=truth ? without sources
        if not question.sources:
            continue
        # If the question ID exists, return its retrieved sources
        # Otherwise, return an empty list.
        retrieved: list[MinimalSource] = retrieved_by_id.get(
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
    """
    Report questions with incomplete retrieval.
    Print question identifiers, recall scores, expected sources,
    retrieved source locations, and the total number of failures.
    Skip questions without expected sources.

    Args:
        student_results: Structured retrieval results.
        dataset: Dataset containing ground-truth questions and sources.
        k: Maximum number of retrieved sources to inspect.

    Raises:
        ValueError: If the dataset contains unanswered questions
            or k is not positive when recall is calculated.
    """

    retrieved_by_id: dict[str, list[MinimalSource]] = {
        result.question_id: result.retrieved_sources
        for result in student_results.search_results
    }

    failed: int = 0

    for question in dataset.rag_questions:
        if not isinstance(question, AnsweredQuestion):
            raise ValueError("Ground truth must contain answered questions")

        if not question.sources:
            continue

        retrieved: list[MinimalSource] = retrieved_by_id.get(
            question.question_id, []
        )

        recall: float = recall_at_k(question.sources, retrieved, k)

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
