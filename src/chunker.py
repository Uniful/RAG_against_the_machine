# chunker.py

"""Structural chunking of Python and Markdown source files."""

import ast
import re
from pathlib import Path
from src.models import Chunk

MAX_CHUNK_SIZE = 2000
DEFAULT_OVERLAP = 200


def get_line_offsets(text: str) -> list[int]:
    """
    Return the starting character offset of each line.
    "Hello\nWorld\nPython"
    [0, 6, 12, 18]  18 represents the end of the document
    """
    offsets = [0]
    lines = text.splitlines(keepends=True)
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    return offsets


def split_span(
    text: str,
    file_path: str,
    start: int,
    end: int,
    max_chunk_size: int = MAX_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Split a character span into overlapping chunks."""
    if not 1 <= max_chunk_size <= MAX_CHUNK_SIZE:
        raise ValueError("Invalid maximum chunk size")
    if overlap < 0:
        raise ValueError("Overlap must not be negative")
    if not 0 <= start <= end <= len(text):
        raise ValueError("Invalid character span")

    # limits the overlap to at most 10% of the chunk size
    overlap = min(overlap, max_chunk_size // 10)
    chunks: list[Chunk] = []

    while start < end:
        # final chunk not to extend beyond the end of text
        chunk_end = min(start + max_chunk_size, end)
        chunk_text = text[start:chunk_end]

        if chunk_text.strip():
            chunks.append(
                Chunk(
                    file_path=file_path,
                    first_character_index=start,
                    last_character_index=chunk_end,
                    text=chunk_text,
                )
            )
        if chunk_end == end:
            break
        start = chunk_end - overlap
    return chunks


def chunk_python(
    text: str,
    file_path: str,
    max_chunk_size: int = MAX_CHUNK_SIZE,
) -> list[Chunk]:
    """Chunk Python code using AST structure."""
    try:
        tree = ast.parse(text)
    # not abbandoning the file but do ordinary overlapping chunks
    except SyntaxError:
        return split_span(
            text, file_path, 0, len(text), max_chunk_size
        )

    offsets = get_line_offsets(text)
    boundaries = [0]

    # not ast.walk(), yes tree.body
    # we want only top-level definitions not nested ones
    for node in tree.body:  # also for async def generate():
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
        ):
            start_line = node.lineno
            # node.lineno identifies line async def, not @decorator
            # Finds the earliest decorator line
            # The * unpacks the all the line numbers of the decorators
            if node.decorator_list:
                start_line = min(
                    start_line,
                    *(d.lineno for d in node.decorator_list),
                )

            start = offsets[start_line - 1]
            boundaries.append(start)  # e.g. [0, 50, 200, 400, 600]

    boundaries.append(len(text))
    boundaries = sorted(set(boundaries))  # after set, need to be sorted

    chunks: list[Chunk] = []
    # (0, 50), (50, 200), (200, 400), (400, 600)
    for start, end in zip(boundaries, boundaries[1:]):
        chunks.extend(
            split_span(
                text, file_path, start, end, max_chunk_size
            )
        )
    return chunks


def chunk_markdown(
    text: str,
    file_path: str,
    max_chunk_size: int = MAX_CHUNK_SIZE,
) -> list[Chunk]:
    """Chunk Markdown documents using heading boundaries."""
    boundaries: list[int] = [0]
    offset: int = 0
    # marker, track  a commented code fence block ``` or ~~~
    # an empty string means we are outside a fenced code block
    fence: str = ""

    lines: list[str] = text.splitlines(keepends=True)
    for line in lines:
        stripped: str = line.lstrip()
        # check for fenced code block markers (``` or ~~~)
        # ? how marker looks like: re.Match object; span=(0, 3), match='```' ?
        # ? what is inside of marker.group?
        marker: re.Match[str] | None = re.match(r"(`{3,}|~{3,})", stripped)

        if marker:  # ``` or ~~~
            # group(0) returns the entire match.
            # group(1) returns the 1st capturing group, defined by parentheses
            current: str = marker.group(0)  # ``` or ~~~

            if not fence:  # entering a fenced code block
                fence = current
            # closing fence must contain at least as many chars as opening one
            # closing fence may be followed by spaces or tabs, but not by text
            elif (  # inside a fenced code block, check if we are closing it
                current[0] == fence[0]  # or ``` must end with ````
                and len(current) >= len(fence)  # fence can be 3 or more char
                and not stripped[len(current):].strip()  # empty or whitespace
            ):
                fence = ""  # exit the fenced code block
            else:  # inside a fenced code block, but not closing it
                pass  # do nothing, just continue
        # heading outside a fenced code block # - ###### Heading
        elif not fence and re.match(r"^#{1,6}\s+", stripped):
            boundaries.append(offset)  # position of the heading line in text

        offset += len(line)

    boundaries.append(len(text))  # the end of the document is also a boundary
    boundaries = sorted(set(boundaries))

    chunks: list[Chunk] = []
    for start, end in zip(boundaries, boundaries[1:]):
        chunks.extend(  # append lst[Chunk] from split_span to chunks
            split_span(
                text, file_path, start, end, max_chunk_size
            )
        )

    return chunks


def chunk_file(
    path: Path,
    max_chunk_size: int = MAX_CHUNK_SIZE,  # assigns if missing
) -> list[Chunk]:
    """Read a source file and apply its chunking strategy."""
    if not 1 <= max_chunk_size <= MAX_CHUNK_SIZE:
        raise ValueError("Invalid maximum chunk size")

    # OSError (FileNotFoundError, PermissionError, IsADirectoryError,
    #          NotADirectoryError)
    # UnicodeError (UnicodeDecodeError, UnicodeEncodeError)
    try:
        text: str = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):  # if either of these occurs
        return []
    # except (OSError, UnicodeDecodeError) as error:
    #     print(f"Skipping {path}: {error}")  # replace with logging.warning()
    #     return []

    # skip empty or whitespace-only or null-byte files
    # "\x00" - simple indicator that file is probably unsuitable for indexing
    if not text.strip() or "\x00" in text:  # '\0' in C, "\x00" in Python
        return []
    # Convert the Path object into a POSIX-style string
    # project-relative paths e.g. Path("data/raw/file.txt")
    file_path: str = path.as_posix()  # return str in POSIX format, with (/)
    suffix: str = path.suffix.lower()

    if suffix == ".py":
        return chunk_python(text, file_path, max_chunk_size)

    if suffix in (".md", ".markdown"):
        return chunk_markdown(text, file_path, max_chunk_size)

    return split_span(
        text, file_path, 0, len(text), max_chunk_size
    )
