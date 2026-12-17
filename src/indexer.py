# indexer.py

"""Build and persist a BM25 index of the source corpus."""

import json
from pathlib import Path
from time import perf_counter  # 300 seconds max for indexing
from typing import Any

import bm25s
from tqdm import tqdm

from src.chunker import MAX_CHUNK_SIZE, chunk_file
from src.models import Chunk
from src.tokenizer import tokenize


CORPUS_DIR: Path = Path("data/raw/vllm-0.10.1")
PROCESSED_DIR: Path = Path("data/processed")

# Membership checking in a set has average time complexity of O(1).
SUPPORTED_SUFFIXES: set[str] = {
    ".py",
    ".md",
    ".markdown",
    ".rst",
    ".txt",
    ".yaml",  # configuration files
    ".yml",
    ".json",
    ".toml",
    ".sh",
    ".cpp",
    ".c",
    ".h",
    ".hpp",
    ".cu",  # vLLM uses CUDA for GPU-accelerated operations
    ".cuh",  # cuda can have useful info for code-related questions
}

EXCLUDED_DIRS: set[str] = {
    ".git",
    "__pycache__",
    ".venv",
    "build",
    "dist",
}


def discover_files(corpus_dir: Path) -> list[Path]:
    """
    arguments: data/raw/vllm-0.10.1
    returns: list of all paths to supported source files in the corpus
    Discover supported source files in the corpus.
    Exclude configured directories and sort paths for deterministic ordering.
    Args:
        corpus_dir: Root directory of the source corpus.

    Returns:
        Sorted list of supported source file paths.

    Raises:
        FileNotFoundError: If the corpus path is not a directory.
    """
    if not corpus_dir.is_dir():
        raise FileNotFoundError(
            f"Corpus directory not found: {corpus_dir}"
        )

    files: list[Path] = []
    # recursive search for all ("*") files, dir. or (".py)"
    for path in corpus_dir.rglob("*"):
        if not path.is_file():
            continue

        # data/raw/vllm-0.10.1(corpus_dir/docs/features/lora.md ->
        #   -> docs/features/lora.md
        relative_path: Path = path.relative_to(corpus_dir)
        # check whether a file belongs to an excluded directory
        # .parts: tuple : ('docs', 'features', 'lora.md')
        if any(
            part in EXCLUDED_DIRS
            for part in relative_path.parts  # Path.parts
        ):
            continue

        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue

        files.append(path)
    # Sorting gives us deterministic (predictable, repeatable) ordering
    return sorted(files)  # sorted - good engineering practice


def collect_chunks(
    files: list[Path],
    max_chunk_size: int = MAX_CHUNK_SIZE,
) -> list[Chunk]:
    """
    arguments: list of paths
    returns: list of Chunks
    Read and chunk all discovered source files.
    Args:
        files: Source file paths to process.
        max_chunk_size: Maximum number of characters per chunk.

    Returns:
        List of chunks in file and document order.

    Raises:
        ValueError: If a processed file receives an invalid chunk size.
    """
    chunks: list[Chunk] = []
    # just wrap any iterable with tqdm(iterable), and you're done
    # tqdm = progress in Arabic (taqadum, تقدّم)
    # tqdm = I love you so much in Spanish (te quiero demasiado)
    for path in tqdm(
        files,
        desc="Chunking files",
        unit="file",
    ):
        file_chunks: list[Chunk] = chunk_file(path, max_chunk_size)
        chunks.extend(file_chunks)  # extend existing list
    return chunks  # [chunk1, chunk2, chunk3, chunk4, chunk5]


def save_index(
    chunks: list[Chunk],
    output_dir: Path,
    corpus_dir: Path = CORPUS_DIR,
) -> None:
    """
    Tokenize chunks
    - build and persist/save "bm25_index"
    - save chunks from input: to dict -> "chunks.json"
    Build and persist a BM25 index and its associated chunks.
    Tokenize filenames and chunk text, build a Lucene-style BM25 index,
    and save the index and chunk metadata in matching order.

    Args:
        chunks: Source chunks to index.
        output_dir: Directory for bm25_index and chunks.json.
        corpus_dir: Root directory of the source corpus.

    Raises:
        ValueError: If no chunks or searchable tokens are available.
        OSError: If an output directory or file cannot be written.
    """
    if not chunks:
        raise ValueError("No chunks available for indexing")

    # not using bm25s.tokenize(), used own tokenize() function
    # # "load_model" -> ["load_model", "load", "model"]
    tokenized_chunks: list[list[str]] = [
        # tokenize filename and text attribute of Chunk object
        tokenize(
            Path(chunk.file_path).relative_to(corpus_dir).as_posix()
            + " " + chunk.text)
        for chunk in tqdm(
            chunks,
            desc="Tokenizing chunks",
            unit="chunk",
        )
    ]

    if not any(tokenized_chunks):
        raise ValueError("No searchable tokens found")

    # k1 - controls how much repeated words influence the score
    # b - controls how much document length influences the score
    bm25_index = bm25s.BM25(
        method="lucene",
        k1=1.5,
        b=0.75,
    )
    # Tokenized chunks -> Create vocabulary ->
    # -> Calculate term frequencies ->
    # -> Calculate doc frequencies -> Calculate IDF ->
    # -> Calculate BM25 contributions ->
    # -> Build sparse index
    bm25_index.index(tokenized_chunks)

    # parents=True	Create missing parent directories
    # exist_ok=True	Dont raise error if the directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # convert Path object to str so compatible with library interface
    bm25_index.save(str(output_dir / "bm25_index"))

    # model_dump() converts Pydantic object to a Python dict
    chunks_data: list[dict[str, Any]] = [
        chunk.model_dump()
        for chunk in chunks
    ]

    chunks_path: Path = output_dir / "chunks.json"

    with chunks_path.open("w", encoding="utf-8") as file:
        json.dump(
            chunks_data,
            file,
            ensure_ascii=False,
            indent=2,
        )


def build_index(
    max_chunk_size: int = MAX_CHUNK_SIZE,
    corpus_dir: Path = CORPUS_DIR,
    output_dir: Path = PROCESSED_DIR,
) -> None:
    """
    Run the complete corpus indexing pipeline.
    Discover files, collect chunks, save the index, and report elapsed time.

    Args:
        max_chunk_size: Maximum number of characters per chunk.
        corpus_dir: Root directory of the source corpus.
        output_dir: Directory for the generated index and chunks.

    Raises:
        TypeError: If max_chunk_size is not an integer.
        ValueError: If the chunk size is invalid or no supported files,
            chunks, or searchable tokens are available.
        FileNotFoundError: If the corpus directory does not exist.
        OSError: If index persistence fails.
    """
    if type(max_chunk_size) is not int:
        raise TypeError("Maximum chunk size must be an integer")
    if not 1 <= max_chunk_size <= MAX_CHUNK_SIZE:
        raise ValueError("Invalid maximum chunk size")

    start_time: float = perf_counter()

    files: list[Path] = discover_files(corpus_dir)

    if not files:
        raise ValueError("No supported source files found")

    print(f"Discovered {len(files)} source files")

    chunks: list[Chunk] = collect_chunks(files, max_chunk_size)

    print(f"Generated {len(chunks)} chunks")

    save_index(chunks, output_dir, corpus_dir)

    elapsed: float = perf_counter() - start_time

    print(f"Indexing completed in {elapsed:.2f} seconds")
    print(f"Indices saved under {output_dir}/")
