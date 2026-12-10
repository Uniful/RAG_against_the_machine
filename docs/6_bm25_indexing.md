# BM25 — Indexing and retrieval

```bash
data/raw/vllm-0.10.1/
          │
          ▼
    Discover files
          │
          ▼
    Filter useful files
          │
          ▼
      chunk_file()
          │
          ▼
      list[Chunk]
          │
          ▼
       tokenize()
          │
          ▼
    list[list[str]]
          │
          ▼
!!! BM25S.index() !!! HERE!
          │
          ▼
     Save to disk
```

## 1. Why create an index?

Indexing prepares a searchable knowledge base once, rather than reading all original files and recalculating statistics for every question. Retrieval uses that saved index to rank chunks.

## 2. Original chunks and tokenization

```python
chunks = [
    "model model engine",
    "model lora adapter",
    "model model model cache"
]
tokens = [chunk.split() for chunk in chunks]
```

| Chunk ID | Text | Length in tokens |
|---|---|---:|
| 0 | model model engine | 3 |
| 1 | model lora adapter | 3 |
| 2 | model model model cache | 4 |

Each chunk ID corresponds to its position in the list. The average document length (`avgdl`) is 10 / 3.

## 3. Vocabulary

An illustrative vocabulary assigns numerical IDs to unique tokens:

```python
vocabulary = {
    "model": 0, "engine": 1, "lora": 2,
    "adapter": 3, "cache": 4
}
```

The tokenized documents can then be represented as numbers:

```python
[[0, 0, 1], [0, 2, 3], [0, 0, 0, 4]]
```

## 4. Inverted index

Instead of organizing information only as chunk → words, an inverted index organizes it as word → chunks. It can also record the frequency of each word in each chunk.

```python
inverted_index = {
    "model": {0: 2, 1: 1, 2: 3},
    "engine": {0: 1},
    "lora": {1: 1},
    "adapter": {1: 1},
    "cache": {2: 1}
}
```

| Token | Chunk 0 | Chunk 1 | Chunk 2 |
|---|---:|---:|---:|
| model | 2 | 1 | 3 |
| engine | 1 | 0 | 0 |
| lora | 0 | 1 | 0 |
| adapter | 0 | 1 | 0 |
| cache | 0 | 0 | 1 |

This is a term frequency matrix. Document frequency (DF) counts the chunks containing a word, not its total occurrences. For example, `model` has DF = 3, while `lora` has DF = 1.

## 5. Precomputed BM25 contributions

BM25 uses term frequency, inverse document frequency (IDF), frequency saturation and document length normalization.

Using the illustrative formula from the BM25 lesson:

```text
IDF = ln(1 + (N - DF + 0.5) / (DF + 0.5))
contribution = IDF * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl))
```

With `k1 = 1.5` and `b = 0.75`, the approximate contributions are:

| Token | Chunk 0 | Chunk 1 | Chunk 2 |
|---|---:|---:|---:|
| model | 0.197 | 0.140 | 0.212 |
| engine | 1.027 | 0 | 0 |
| lora | 0 | 1.027 | 0 |
| adapter | 0 | 1.027 | 0 |
| cache | 0 | 0 | 0.900 |

These are precomputed relevance contributions, not probabilities. BM25S may produce different numerical values depending on its scoring variant.

## 6. Retrieval

For the query `model lora`, add the contributions of the matching query tokens:

| Token | Chunk 0 | Chunk 1 | Chunk 2 |
|---|---:|---:|---:|
| model | 0.197 | 0.140 | 0.212 |
| lora | 0 | 1.027 | 0 |
| Total | 0.197 | 1.167 | 0.212 |

The ranked results are approximately:

```python
[(1, 1.167), (2, 0.212), (0, 0.197)]
```

Chunk 1 wins. We did not need to read the original files again.

## 7. BM25S experiment

Run in a separate learning directory, not necessarily in the actual project:

```bash
uv run --with bm25s python
```

```python
import bm25s

chunks = [
    "model model engine",
    "model lora adapter",
    "model model model cache"
]
tokens = bm25s.tokenize(chunks)
retriever = bm25s.BM25(k1=1.5, b=0.75)
retriever.index(tokens)
retriever.save("test_index", corpus=chunks)
```

Exit Python and inspect the index:

```bash
ls -lh test_index/
cat test_index/vocab.index.json
```

To load and search it in another Python session:

```python
import bm25s

retriever = bm25s.BM25.load("test_index", load_corpus=True)
query_tokens = bm25s.tokenize("model lora")
results, scores = retriever.retrieve(query_tokens, k=2)
for chunk, score in zip(results[0], scores[0]):
    print(chunk, score)
```

imagine bm25s returns:
```bash
results = [[42, 17, 103]]  # id of chunks
scores = [[8.52, 6.31, 4.12]]  # scores of those chunks
```
chunks are already ranked by relevance  
we can access the IDs using: results[0]  
or retrieve the corresponding objects: self.chunks[42]  
or using a list comprehension:  
return [self.chunks[int(chunk_id)] for chunk_id in results[0]]  

The first dimension represents the question; the second represents its retrieved results. The example uses the default tokenizer for learning; our proposed project tokenizer preserves complete identifiers and their components.

## 8. Saved index files and sparse matrices

Typical BM25S files (names depend on version):

```text
data/processed/bm25_index/
    vocab.index.json
    params.index.json
    data.csc.index.npy  # csc: compressed sparse column
    indices.csc.index.npy  # .npy
    indptr.csc.index.npy  # NumPy binary array storage format
```

check the total disk usage for your output data:  
```bash
du -sh data/processed/
```
-- output:
45M	data/processed/  

```bash
uv run python
import json
from pathlib import Path
path = Path("data/processed/chunks.json")
chunks = json.loads(path.read_text(encoding="utf-8"))
print(len(chunks))
print(chunks[0])
print(json.dumps(chunks[0], indent=4))
```

```bash
from src.models import Chunk
chunk = Chunk.model_validate(chunks[0])
print(chunk.file_path)
print(chunk.first_character_index)
print(chunk.last_character_index)
print(chunk.text)
```

| File | Purpose |
|---|---|
| vocab.index.json | Token-to-ID mapping |
| params.index.json | Index configuration |
| data.csc.index.npy | Stored relevance contributions |
| indices.csc.index.npy | Numerical indices of stored entries |
| indptr.csc.index.npy | Boundaries locating entries in the sparse matrix |

A sparse matrix avoids storing unnecessary zeros. With 20,000 chunks and 30,000 vocabulary terms, a dense matrix would contain 600 million values. Most terms occur in only a small fraction of chunks.

## 9. Chunk metadata in our RAG project

BM25 needs searchable text, but the moulinette needs exact source locations. Our proposed internal model is:

```python
from pydantic import BaseModel

class Chunk(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int
    text: str
```

Proposed layout:

```text
data/processed/
    bm25_index/
    chunks.json
```

Illustrative `chunks.json` (fictional source files):

```json
[
    {
        "file_path": "data/raw/vllm-0.10.1/example.py",
        "first_character_index": 0,
        "last_character_index": 18,
        "text": "model model engine"
    },
    {
        "file_path": "data/raw/vllm-0.10.1/example.md",
        "first_character_index": 0,
        "last_character_index": 18,
        "text": "model lora adapter"
    },
    {
        "file_path": "data/raw/vllm-0.10.1/cache.py",
        "first_character_index": 0,
        "last_character_index": 23,
        "text": "model model model cache"
    }
]
```

Keep the chunk order identical to the indexed document order. When BM25 returns document ID 1, access `chunks[1]` to recover its metadata. Character offsets must satisfy:

```python
chunk.text == original_text[chunk.first_character_index:chunk.last_character_index]
```

## 10. Indexing versus retrieval

| | Indexing | Retrieval |
|---|---|---|
| Input | All chunks | A question |
| Tokenization | All chunks | Question |
| Corpus statistics | Calculate | Reuse |
| Index | Build and save | Load and query |
| Output | Persistent index | Ranked chunks |
| Frequency | Once per corpus version | Every question |

```bash
uv run python -m src index --max_chunk_size 2000
uv run python -m src search "How do I load a LoRA adapter?" --k 5
```

Indexing: read files → chunk → tokenize → build BM25 index → save index and metadata.

Retrieval: load index → tokenize query → rank chunks → recover source locations.

Neither operation requires Qwen. The LLM is used later to generate an answer from retrieved context.

## 11. What to know for peer evaluation

Understand why indexing is useful, what an inverted index is, why precomputed scores and sparse matrices improve efficiency, how persistence works, and how document IDs map to source metadata. You do not need to implement BM25 or NumPy sparse storage from scratch for our proposed library-based approach.

These are learning notes, not final project code. The proposed architecture and library behavior still need testing.
