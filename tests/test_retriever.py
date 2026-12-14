"""Tests for loading and searching a persisted BM25 index."""

from pathlib import Path

import pytest

from src.indexer import build_index
from src.models import Chunk
from src.retriever import Retriever


@pytest.fixture
def index_dir(tmp_path: Path) -> Path:
    """
    Create temporary corpus
    Build BM25 index out of it
    """
    corpus: Path = tmp_path / "corpus"
    corpus.mkdir()  # .mkdir = method of the Path class
    # write_text() creates the file if it does not exist,
    # writes the content and closes the file automatically.
    # If the file already exists, it overwrites its contents.
    (corpus / "adapter.md").write_text(
        "# LoRA\nA LoRA adapter can be loaded dynamically.\n",
        encoding="utf-8",
    )
    (corpus / "cache.md").write_text(  # write_text = Path.method
        "# Cache\nThe cache stores attention keys and values.\n",
        encoding="utf-8",
    )
    (corpus / "engine.py").write_text(
        "def start_engine():\n    return 'engine'\n",
        encoding="utf-8",
    )
    output: Path = tmp_path / "processed"
    build_index(corpus_dir=corpus, output_dir=output)
    return output


@pytest.fixture
def retriever(index_dir: Path) -> Retriever:
    """Load that previously written temporary index for a test."""
    return Retriever(index_dir)


def test_load_index(retriever: Retriever) -> None:
    """Load all three chunks from the saved index."""
    assert len(retriever.chunks) == 3


def test_missing_chunks(index_dir: Path) -> None:
    """Reject an index with missing chunk metadata."""
    (index_dir / "chunks.json").unlink()  # deletes tmp file
    with pytest.raises(FileNotFoundError):
        Retriever(index_dir)


def test_missing_bm25_index(index_dir: Path) -> None:
    """Reject missing BM25 index files."""
    (index_dir / "bm25_index").rename(index_dir / "backup")
    with pytest.raises(FileNotFoundError):
        Retriever(index_dir)


def test_valid_question(retriever: Retriever) -> None:
    """Retrieve a chunk matching the query."""
    results = retriever.search("LoRA adapter", 1)
    assert results
    assert "adapter" in results[0].text.lower()


def test_result_type(retriever: Retriever) -> None:
    """Return Pydantic Chunk objects."""
    results = retriever.search("adapter", 2)
    assert all(isinstance(chunk, Chunk) for chunk in results)


def test_result_count(retriever: Retriever) -> None:
    """Return exactly the requested number of chunks."""
    assert len(retriever.search("adapter", 2)) == 2


def test_relevance_order(retriever: Retriever) -> None:
    """Rank the matching document above unrelated documents."""
    results = retriever.search("cache attention", 3)
    assert Path(results[0].file_path).name == "cache.md"


def test_multiple_searches(retriever: Retriever) -> None:
    """Search different questions with the same loaded index."""
    first = retriever.search("adapter", 1)
    second = retriever.search("cache", 1)
    assert Path(first[0].file_path).name == "adapter.md"
    assert Path(second[0].file_path).name == "cache.md"


def test_empty_question(retriever: Retriever) -> None:
    """Reject an empty question."""
    with pytest.raises(ValueError):
        retriever.search("", 1)


def test_whitespace_question(retriever: Retriever) -> None:
    """Reject a question containing only whitespace."""
    with pytest.raises(ValueError):
        retriever.search("  \t\n", 1)


def test_punctuation_question(retriever: Retriever) -> None:
    """Reject a question containing no searchable tokens."""
    with pytest.raises(ValueError):
        retriever.search("???", 1)


def test_zero_k(retriever: Retriever) -> None:
    """Reject a request for zero chunks."""
    with pytest.raises(ValueError):
        retriever.search("adapter", 0)


def test_negative_k(retriever: Retriever) -> None:
    """Reject a negative number of chunks."""
    with pytest.raises(ValueError):
        retriever.search("adapter", -1)


def test_k_exceeds_chunks(retriever: Retriever) -> None:
    """Reject a request exceeding the number of indexed chunks."""
    with pytest.raises(ValueError):
        retriever.search("adapter", len(retriever.chunks) + 1)
