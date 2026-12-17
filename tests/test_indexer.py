"""Tests for the corpus indexing pipeline."""

import json
from pathlib import Path

import bm25s
import pytest

from src.indexer import (
    build_index,
    collect_chunks,
    discover_files,
    save_index,
)
from src.models import Chunk
from src.tokenizer import tokenize


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """Create a small temporary corpus for indexing tests."""
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "engine.py").write_text(
        "def load_model():\n    return 'engine'\n",
        encoding="utf-8",
    )
    docs = root / "docs"
    docs.mkdir()
    (docs / "adapter.md").write_text(
        "# LoRA\nA LoRA adapter can be loaded dynamically.\n",
        encoding="utf-8",
    )
    return root


def test_discover_supported_files(corpus: Path) -> None:
    files = discover_files(corpus)
    assert len(files) == 2
    assert corpus / "engine.py" in files
    assert corpus / "docs" / "adapter.md" in files


def test_discover_unsupported_files(corpus: Path) -> None:
    (corpus / "image.png").write_bytes(b"image")
    assert len(discover_files(corpus)) == 2


def test_discover_excluded_directories(corpus: Path) -> None:
    excluded = corpus / "__pycache__"
    excluded.mkdir()
    (excluded / "ignored.py").write_text("x = 1", encoding="utf-8")
    assert len(discover_files(corpus)) == 2


def test_discover_sorted_files(corpus: Path) -> None:
    files = discover_files(corpus)
    assert files == sorted(files)


def test_discover_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_files(tmp_path / "missing")


def test_discover_empty_directory(tmp_path: Path) -> None:
    assert discover_files(tmp_path) == []


def test_collect_chunks(corpus: Path) -> None:
    files = discover_files(corpus)
    chunks = collect_chunks(files)
    assert chunks
    assert {chunk.file_path for chunk in chunks} == {
        path.as_posix() for path in files
    }
    for chunk in chunks:
        text = Path(chunk.file_path).read_text(encoding="utf-8")
        start = chunk.first_character_index
        end = chunk.last_character_index
        assert 0 <= start < end <= len(text)
        assert chunk.text == text[start:end]
        assert len(chunk.text) <= 2000


def test_collect_custom_chunk_size(corpus: Path) -> None:
    chunks = collect_chunks(discover_files(corpus), 20)
    assert chunks
    assert all(len(chunk.text) <= 20 for chunk in chunks)


def test_collect_empty_files_list() -> None:
    assert collect_chunks([]) == []


def test_save_index(corpus: Path, tmp_path: Path) -> None:
    chunks = collect_chunks(discover_files(corpus))
    output = tmp_path / "processed"
    save_index(chunks, output, corpus)
    assert (output / "bm25_index").is_dir()
    assert (output / "chunks.json").is_file()
    saved = json.loads(
        (output / "chunks.json").read_text(encoding="utf-8")
    )
    restored = [Chunk.model_validate(item) for item in saved]
    assert restored == chunks


def test_saved_index_retrieval(corpus: Path, tmp_path: Path) -> None:
    chunks = collect_chunks(discover_files(corpus))
    output = tmp_path / "processed"
    save_index(chunks, output, corpus)
    retriever = bm25s.BM25.load(str(output / "bm25_index"))
    results, scores = retriever.retrieve([tokenize("adapter")], k=1)
    saved = json.loads(
        (output / "chunks.json").read_text(encoding="utf-8")
    )
    chunk_id = int(results[0][0])
    assert 0 <= chunk_id < len(saved)
    assert "adapter" in saved[chunk_id]["text"].lower()
    assert scores[0][0] > 0


def test_save_empty_index(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No chunks"):
        save_index([], tmp_path / "processed")


def test_save_index_without_tokens(tmp_path: Path) -> None:
    chunk = Chunk(
        file_path=(tmp_path / "!!!").as_posix(),
        first_character_index=0,
        last_character_index=3,
        text="!!!",
    )
    with pytest.raises(ValueError, match="No searchable tokens"):
        save_index(chunks=[chunk],
                   output_dir=tmp_path / "processed",
                   corpus_dir=tmp_path)


def test_build_index(corpus: Path, tmp_path: Path) -> None:
    output = tmp_path / "processed"
    build_index(corpus_dir=corpus, output_dir=output)
    assert (output / "bm25_index").is_dir()
    assert (output / "chunks.json").is_file()


def test_build_index_invalid_size(corpus: Path, tmp_path: Path) -> None:
    for size in (0, -1, 2001):
        with pytest.raises(ValueError, match="Invalid maximum chunk size"):
            build_index(size, corpus, tmp_path / "processed")


def test_build_index_empty_corpus(tmp_path: Path) -> None:
    corpus = tmp_path / "empty"
    corpus.mkdir()
    with pytest.raises(ValueError, match="No supported source files"):
        build_index(corpus_dir=corpus, output_dir=tmp_path / "processed")
