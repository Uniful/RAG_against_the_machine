"""Unit tests for the evaluator module."""

import pytest

from src.evaluator import (
    calculate_iou,
    sources_match,
    recall_at_k,
    eval_dataset,
)
from src.models import (
    MinimalSource,
    AnsweredQuestion,
    UnansweredQuestion,
    MinimalSearchResults,
    StudentSearchResults,
    RagDataset,
)


def make_source(
    start: int,
    end: int,
    file_path: str = "example.py",
) -> MinimalSource:
    """Create a sample source for testing."""
    return MinimalSource(
        file_path=file_path,
        first_character_index=start,
        last_character_index=end,
    )


def test_iou_identical_spans() -> None:
    """Identical spans have an IoU of one."""
    assert calculate_iou(
        make_source(0, 100), make_source(0, 100)
    ) == 1.0


def test_iou_no_overlap() -> None:
    """Separate spans have an IoU of zero."""
    assert calculate_iou(
        make_source(0, 100), make_source(200, 300)
    ) == 0.0


def test_iou_adjacent_spans() -> None:
    """Adjacent spans do not overlap."""
    assert calculate_iou(
        make_source(0, 100), make_source(100, 200)
    ) == 0.0


def test_iou_partial_overlap() -> None:
    """Verify partial intersection and union."""
    assert calculate_iou(
        make_source(0, 100), make_source(50, 150)
    ) == pytest.approx(50 / 150)


def test_iou_contained_span() -> None:
    """Verify a span fully contained within another."""
    assert calculate_iou(
        make_source(0, 100), make_source(20, 40)
    ) == pytest.approx(0.2)


def test_iou_empty_spans() -> None:
    """Avoid division by zero for empty spans."""
    assert calculate_iou(
        make_source(0, 0), make_source(0, 0)
    ) == 0.0


def test_sources_match_identical() -> None:
    """Identical sources must match."""
    assert sources_match(make_source(0, 100), make_source(0, 100))


def test_sources_match_different_files() -> None:
    """Identical spans in different files must not match."""
    expected = make_source(0, 100, "first.py")
    retrieved = make_source(0, 100, "second.py")
    assert not sources_match(expected, retrieved)


def test_sources_match_no_overlap() -> None:
    """Sources without overlap must not match."""
    assert not sources_match(make_source(0, 100), make_source(200, 300))


def test_sources_match_at_threshold() -> None:
    """Accept an IoU exactly equal to the threshold."""
    assert sources_match(make_source(0, 100), make_source(0, 5))


def test_sources_match_below_threshold() -> None:
    """Reject an IoU below the threshold."""
    assert not sources_match(make_source(0, 100), make_source(0, 4))


def test_recall_all_sources_found() -> None:
    """Recall is one when all expected sources are found."""
    expected = [make_source(0, 100), make_source(200, 300)]
    retrieved = expected.copy()
    assert recall_at_k(expected, retrieved, 2) == 1.0


def test_recall_partial_match() -> None:
    """Recall is one half when one of two sources is found."""
    expected = [make_source(0, 100), make_source(200, 300)]
    retrieved = [make_source(0, 100)]
    assert recall_at_k(expected, retrieved, 1) == 0.5


def test_recall_no_matches() -> None:
    """Recall is zero when no expected sources are found."""
    expected = [make_source(0, 100)]
    retrieved = [make_source(200, 300)]
    assert recall_at_k(expected, retrieved, 1) == 0.0


def test_recall_empty_retrieved() -> None:
    """Recall is zero when nothing is retrieved."""
    assert recall_at_k([make_source(0, 100)], [], 5) == 0.0


def test_recall_empty_expected() -> None:
    """Handle an empty expected source list."""
    assert recall_at_k([], [], 5) == 0.0


def test_recall_respects_k() -> None:
    """Only the first k retrieved sources are considered."""
    expected = [make_source(0, 100)]
    retrieved = [make_source(200, 300), make_source(0, 100)]
    assert recall_at_k(expected, retrieved, 1) == 0.0
    assert recall_at_k(expected, retrieved, 2) == 1.0


def test_recall_duplicate_retrieved_sources() -> None:
    """Duplicate matches must not inflate recall."""
    expected = [make_source(0, 100)]
    retrieved = [make_source(0, 100), make_source(0, 100)]
    assert recall_at_k(expected, retrieved, 2) == 1.0


def test_recall_invalid_k() -> None:
    """Reject a non-positive k."""
    with pytest.raises(ValueError):
        recall_at_k([], [], 0)


@pytest.fixture
def answered_dataset() -> RagDataset:
    """Create a dataset containing two answered questions."""
    return RagDataset(
        rag_questions=[
            AnsweredQuestion(
                question_id="q1",
                question="What is LoRA?",
                answer="Low-Rank Adaptation",
                sources=[make_source(0, 100)],
            ),
            AnsweredQuestion(
                question_id="q2",
                question="What is CUDA?",
                answer="GPU computing platform",
                sources=[make_source(200, 300)],
            ),
        ]
    )


def test_evaluate_perfect_recall(answered_dataset: RagDataset) -> None:
    """Verify perfect recall across the dataset."""
    results = StudentSearchResults(
        k=5,
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="What is LoRA?",
                retrieved_sources=[make_source(0, 100)],
            ),
            MinimalSearchResults(
                question_id="q2",
                question="What is CUDA?",
                retrieved_sources=[make_source(200, 300)],
            ),
        ],
    )
    metrics = eval_dataset(results, answered_dataset)
    assert metrics[1] == 1.0
    assert metrics[5] == 1.0


def test_evaluate_missing_question(answered_dataset: RagDataset) -> None:
    """A missing question contributes zero recall."""
    results = StudentSearchResults(
        k=5,
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="What is LoRA?",
                retrieved_sources=[make_source(0, 100)],
            ),
        ],
    )
    metrics = eval_dataset(results, answered_dataset)
    assert metrics[5] == 0.5


def test_evaluate_empty_results(answered_dataset: RagDataset) -> None:
    """Empty search results produce zero recall."""
    results = StudentSearchResults(k=5, search_results=[])
    metrics = eval_dataset(results, answered_dataset)
    assert all(value == 0.0 for value in metrics.values())


def test_evaluate_empty_dataset() -> None:
    """Reject a dataset containing no questions."""
    results = StudentSearchResults(k=5, search_results=[])
    dataset = RagDataset(rag_questions=[])
    with pytest.raises(ValueError):
        eval_dataset(results, dataset)


def test_evaluate_unanswered_dataset() -> None:
    """Reject ground truth without expected sources."""
    results = StudentSearchResults(k=5, search_results=[])
    dataset = RagDataset(
        rag_questions=[
            UnansweredQuestion(
                question_id="q1",
                question="What is LoRA?",
            ),
        ]
    )
    with pytest.raises(ValueError):
        eval_dataset(results, dataset)
