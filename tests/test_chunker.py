"""Tests for the RAG chunking strategies."""

from pathlib import Path

import pytest

from src.chunker import (
    MAX_CHUNK_SIZE,
    get_line_offsets,
    split_span,
    chunk_python,
    chunk_markdown,
    chunk_file,
)
from src.models import Chunk


def validate_chunks(
    text: str,
    chunks: list[Chunk],
    max_chunk_size: int = MAX_CHUNK_SIZE,
) -> None:
    """Verify chunk sizes and character offsets."""
    assert chunks, "No chunks were generated"

    for chunk in chunks:
        start = chunk.first_character_index
        end = chunk.last_character_index

        assert 0 <= start < end <= len(text)
        assert 0 < len(chunk.text) <= max_chunk_size
        assert len(chunk.text) == end - start
        assert chunk.text == text[start:end]


def test_get_line_offsets() -> None:
    """Verify character offsets for individual lines."""
    text = "import os\n\nx = 10\n"
    offsets = get_line_offsets(text)
    assert offsets == [0, 10, 11, 18]


def test_get_line_offsets_empty() -> None:
    """Verify offsets for an empty document."""
    assert get_line_offsets("") == [0]


def test_split_span_short() -> None:
    """A short document should produce a single chunk."""
    text = "Hello, this is a short document."
    chunks = split_span(text, "example.txt", 0, len(text))
    assert len(chunks) == 1
    assert chunks[0].file_path == "example.txt"
    validate_chunks(text, chunks)


def test_split_span_long() -> None:
    """An oversized document must be split."""
    text = "a" * 4500
    chunks = split_span(text, "example.txt", 0, len(text))
    assert len(chunks) == 3
    validate_chunks(text, chunks)


def test_split_span_overlap() -> None:
    """Verify the overlap between consecutive chunks."""
    text = "a" * 4500
    chunks = split_span(text, "example.txt", 0, len(text))
    for previous, current in zip(chunks, chunks[1:]):
        overlap = (
            previous.last_character_index
            - current.first_character_index
        )
        assert overlap == 200


def test_split_span_custom_size() -> None:
    """Verify that a custom chunk size is respected."""
    text = "a" * 4500
    chunks = split_span(text, "example.txt", 0, len(text), 500)
    validate_chunks(text, chunks, 500)


def test_chunk_python() -> None:
    """Verify structural chunking of Python functions."""
    text = (
        "import os\n\n"
        "def load_model():\n"
        "    print('Loading')\n\n"
        "def generate_answer():\n"
        "    print('Generating')\n"
    )
    chunks = chunk_python(text, "example.py")
    assert len(chunks) == 3
    assert chunks[0].text.startswith("import os")
    assert chunks[1].text.startswith("def load_model")
    assert chunks[2].text.startswith("def generate_answer")
    validate_chunks(text, chunks)


def test_chunk_python_decorator() -> None:
    """Verify that decorators remain with their functions."""
    text = (
        "import fastapi\n\n"
        "@app.post('/generate')\n"
        "async def generate():\n"
        "    return 'answer'\n"
    )
    chunks = chunk_python(text, "example.py")
    assert len(chunks) == 2
    assert chunks[1].text.startswith("@app.post")
    assert "async def generate" in chunks[1].text
    validate_chunks(text, chunks)


def test_chunk_python_invalid_syntax() -> None:
    """Verify fallback when AST parsing fails."""
    text = "def broken_function(\n"
    chunks = chunk_python(text, "broken.py")
    assert len(chunks) == 1
    assert chunks[0].text == text
    validate_chunks(text, chunks)


def test_chunk_markdown() -> None:
    """Verify Markdown heading boundaries."""
    text = (
        "# Introduction\n\n"
        "Introduction text.\n\n"
        "## Installation\n\n"
        "Installation instructions.\n\n"
        "## Configuration\n\n"
        "Configuration instructions.\n"
    )
    chunks = chunk_markdown(text, "example.md")
    assert len(chunks) == 3
    assert chunks[0].text.startswith("# Introduction")
    assert chunks[1].text.startswith("## Installation")
    assert chunks[2].text.startswith("## Configuration")
    validate_chunks(text, chunks)


def test_chunk_markdown_fence() -> None:
    """Ignore heading-like lines inside fenced code blocks."""
    text = (
        "# Installation\n\n"
        "```bash\n"
        "# This is a Bash comment\n"
        "pip install vllm\n"
        "```\n\n"
        "## Configuration\n"
        "Configuration instructions.\n"
    )
    chunks = chunk_markdown(text, "example.md")
    assert len(chunks) == 2
    assert "# This is a Bash comment" in chunks[0].text
    assert chunks[1].text.startswith("## Configuration")
    validate_chunks(text, chunks)


def test_chunk_markdown_nested_fence() -> None:
    """A shorter fence must not close a longer fence."""
    text = (
        "# Example\n"
        "````markdown\n"
        "```python\n"
        "# Python comment\n"
        "```\n"
        "# Still inside the outer fence\n"
        "````\n"
        "## Next section\n"
        "Some text.\n"
    )
    chunks = chunk_markdown(text, "example.md")
    assert len(chunks) == 2
    assert "# Still inside the outer fence" in chunks[0].text
    assert chunks[1].text.startswith("## Next section")
    validate_chunks(text, chunks)


def test_chunk_file_python(tmp_path: Path) -> None:
    """Verify reading and chunking a Python file."""
    path = tmp_path / "example.py"
    text = "def hello():\n    print('Hello')\n"
    path.write_text(text, encoding="utf-8")
    chunks = chunk_file(path)
    assert len(chunks) == 1
    assert chunks[0].file_path == path.as_posix()
    validate_chunks(text, chunks)


def test_chunk_file_missing(tmp_path: Path) -> None:
    """A missing file should return no chunks."""
    path = tmp_path / "missing.py"
    assert chunk_file(path) == []


def test_chunk_file_empty(tmp_path: Path) -> None:
    """An empty file should return no chunks."""
    path = tmp_path / "empty.md"
    path.write_text("", encoding="utf-8")
    assert chunk_file(path) == []


def test_chunk_file_invalid_utf8(tmp_path: Path) -> None:
    """Invalid UTF-8 should return no chunks."""
    path = tmp_path / "binary.dat"
    path.write_bytes(b"\xff\xfe")
    assert chunk_file(path) == []


def test_chunk_file_null_character(tmp_path: Path) -> None:
    """Files containing null characters should be skipped."""
    path = tmp_path / "binary.dat"
    path.write_bytes(b"Hello\x00World")
    assert chunk_file(path) == []


def test_chunk_file_invalid_size(tmp_path: Path) -> None:
    """An invalid chunk size should raise ValueError."""
    path = tmp_path / "example.txt"
    path.write_text("Hello", encoding="utf-8")
    with pytest.raises(ValueError):
        chunk_file(path, 3000)


def test_vllm_markdown() -> None:
    """Verify chunking of a real vLLM documentation file."""
    path = Path("data/raw/vllm-0.10.1/docs/features/lora.md")
    if not path.exists():
        pytest.skip("vLLM corpus is not installed")
    text = path.read_text(encoding="utf-8")
    chunks = chunk_file(path)
    validate_chunks(text, chunks)
    for chunk in chunks:
        assert chunk.file_path == path.as_posix()


def test_vllm_python() -> None:
    """Verify chunking of a real vLLM Python file."""
    path = Path(
        "data/raw/vllm-0.10.1/"
        "vllm/entrypoints/openai/api_server.py"
    )
    if not path.exists():
        pytest.skip("vLLM corpus is not installed")
    text = path.read_text(encoding="utf-8")
    chunks = chunk_file(path)
    validate_chunks(text, chunks)
    for chunk in chunks:
        assert chunk.file_path == path.as_posix()
