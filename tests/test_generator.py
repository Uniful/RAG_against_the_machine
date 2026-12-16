"""Unit tests for the generator module."""

from pathlib import Path

import pytest

from unittest.mock import patch

from src.generator import Generator, MAX_INPUT_TOKENS
from src.generator import reconstruct_chunks
from src.models import Chunk, MinimalSource
from src.chunker import MAX_CHUNK_SIZE


@pytest.fixture
def corpus_dir(tmp_path: Path) -> Path:
    """Create a temporary corpus with a sample source file."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()

    file = corpus / "example.md"
    file.write_text("abcdefghij" * 300, encoding="utf-8")

    return corpus


@pytest.fixture
def generator() -> Generator:
    """Create a generator without loading the language model."""
    return Generator.__new__(Generator)


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    """Create two sample chunks in relevance order."""
    return [
        Chunk(
            file_path="first.md",
            first_character_index=0,
            last_character_index=12,
            text="LoRA adapter",
        ),
        Chunk(
            file_path="second.md",
            first_character_index=0,
            last_character_index=12,
            text="GPU parallel",
        ),
    ]


def test_reconstruct_valid_source(corpus_dir: Path) -> None:
    """Verify that a valid source is reconstructed correctly."""
    source = MinimalSource(
        file_path=str(corpus_dir / "example.md"),
        first_character_index=2,
        last_character_index=7,
    )

    chunks = reconstruct_chunks([source], corpus_dir)

    assert len(chunks) == 1
    assert chunks[0].text == "cdefg"
    assert chunks[0].file_path == source.file_path
    assert chunks[0].first_character_index == 2
    assert chunks[0].last_character_index == 7


def test_reconstruct_multiple_sources(corpus_dir: Path) -> None:
    """Verify that multiple sources preserve their order."""
    sources = [
        MinimalSource(
            file_path=str(corpus_dir / "example.md"),
            first_character_index=0,
            last_character_index=3,
        ),
        MinimalSource(
            file_path=str(corpus_dir / "example.md"),
            first_character_index=3,
            last_character_index=6,
        ),
    ]

    chunks = reconstruct_chunks(sources, corpus_dir)

    assert len(chunks) == 2
    assert chunks[0].text == "abc"
    assert chunks[1].text == "def"


def test_reconstruct_empty_sources(corpus_dir: Path) -> None:
    """Verify that an empty source list returns an empty list."""
    assert reconstruct_chunks([], corpus_dir) == []


def test_missing_source_file(corpus_dir: Path) -> None:
    """Reject a nonexistent source file."""
    source = MinimalSource(
        file_path=str(corpus_dir / "missing.md"),
        first_character_index=0,
        last_character_index=10,
    )

    with pytest.raises(FileNotFoundError):
        reconstruct_chunks([source], corpus_dir)


def test_source_outside_corpus(corpus_dir: Path) -> None:
    """Reject a source located outside the corpus."""
    outside_file = corpus_dir.parent / "outside.md"
    outside_file.write_text("Outside corpus", encoding="utf-8")

    source = MinimalSource(
        file_path=str(outside_file),
        first_character_index=0,
        last_character_index=7,
    )

    with pytest.raises(ValueError, match="Source outside corpus"):
        reconstruct_chunks([source], corpus_dir)


def test_negative_start_index(corpus_dir: Path) -> None:
    """Reject a negative starting index."""
    source = MinimalSource(
        file_path=str(corpus_dir / "example.md"),
        first_character_index=-1,
        last_character_index=10,
    )

    with pytest.raises(ValueError, match="Invalid source span"):
        reconstruct_chunks([source], corpus_dir)


def test_end_index_beyond_file(corpus_dir: Path) -> None:
    """Reject an ending index beyond the file length."""
    source = MinimalSource(
        file_path=str(corpus_dir / "example.md"),
        first_character_index=0,
        last_character_index=3001,
    )

    with pytest.raises(ValueError, match="Invalid source span"):
        reconstruct_chunks([source], corpus_dir)


def test_reversed_indices(corpus_dir: Path) -> None:
    """Reject a starting index greater than the ending index."""
    source = MinimalSource(
        file_path=str(corpus_dir / "example.md"),
        first_character_index=100,
        last_character_index=50,
    )
    with pytest.raises(ValueError, match="Invalid source span"):
        reconstruct_chunks([source], corpus_dir)


def test_equal_indices(corpus_dir: Path) -> None:
    """Reject an empty source span."""
    source = MinimalSource(
        file_path=str(corpus_dir / "example.md"),
        first_character_index=10,
        last_character_index=10,
    )
    with pytest.raises(ValueError, match="Invalid source span"):
        reconstruct_chunks([source], corpus_dir)


def test_chunk_exceeds_maximum_size(corpus_dir: Path) -> None:
    """Reject a chunk exceeding the maximum allowed size."""
    source = MinimalSource(
        file_path=str(corpus_dir / "example.md"),
        first_character_index=0,
        last_character_index=MAX_CHUNK_SIZE + 1,
    )
    with pytest.raises(ValueError, match="max chunk size"):
        reconstruct_chunks([source], corpus_dir)


def test_chunk_at_maximum_size(corpus_dir: Path) -> None:
    """Accept a chunk exactly at the maximum allowed size."""
    source = MinimalSource(
        file_path=str(corpus_dir / "example.md"),
        first_character_index=0,
        last_character_index=MAX_CHUNK_SIZE,
    )
    chunks = reconstruct_chunks([source], corpus_dir)
    assert len(chunks[0].text) == MAX_CHUNK_SIZE


def test_prompt_contains_question(
    generator: Generator,
    sample_chunks: list[Chunk],
) -> None:
    """Verify that the question is included in the prompt."""
    question = "How does LoRA work?"

    with patch.object(generator, "count_tokens", return_value=100):
        prompt = generator.build_prompt(question, sample_chunks)

    assert question in prompt


def test_prompt_contains_sources(
    generator: Generator,
    sample_chunks: list[Chunk],
) -> None:
    """Verify that source paths and text are included."""
    with patch.object(generator, "count_tokens", return_value=100):
        prompt = generator.build_prompt("Explain LoRA", sample_chunks)

    assert "first.md" in prompt
    assert "second.md" in prompt
    assert "LoRA adapter" in prompt
    assert "GPU parallel" in prompt


def test_prompt_reduces_context(
    generator: Generator,
    sample_chunks: list[Chunk],
) -> None:
    """Remove the least relevant chunk if the budget is exceeded."""
    with patch.object(
        generator,
        "count_tokens",
        side_effect=[MAX_INPUT_TOKENS + 1, MAX_INPUT_TOKENS],
    ):
        prompt = generator.build_prompt("Explain LoRA", sample_chunks)

    assert "first.md" in prompt
    assert "second.md" not in prompt


def test_prompt_preserves_original_chunks(
    generator: Generator,
    sample_chunks: list[Chunk],
) -> None:
    """Verify that context reduction does not modify input chunks."""
    with patch.object(
        generator,
        "count_tokens",
        side_effect=[MAX_INPUT_TOKENS + 1, 100],
    ):
        generator.build_prompt("Explain LoRA", sample_chunks)

    assert len(sample_chunks) == 2
    assert sample_chunks[0].file_path == "first.md"
    assert sample_chunks[1].file_path == "second.md"


def test_prompt_exceeds_budget(
    generator: Generator,
) -> None:
    """Reject a prompt exceeding the budget without context."""
    with patch.object(
        generator,
        "count_tokens",
        return_value=MAX_INPUT_TOKENS + 1,
    ):
        with pytest.raises(ValueError, match="token budget"):
            generator.build_prompt("Explain LoRA", [])
