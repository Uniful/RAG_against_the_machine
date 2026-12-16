download/unzip moulinette

uv run python -m src index --max_chunk_size 2000

uv run python -m src search "How to configure the OpenAI server?" --k 5


                      __main__.py
                           │
                           ▼
                         cli.py
                           │
        ┌──────────┬───────┴───────┬───────────┐
        ▼          ▼               ▼           ▼
    indexer.py  retriever.py  generator.py  evaluator.py
        │          │
        ▼          │
    chunker.py     │
        │          │
        ▼          ▼
        tokenizer.py


### Indexing pipeline

uv run python -m src index --max_chunk_size 2000
```bash
cli.py
    │
    ▼
indexer.py
    │
    ├── Discover files using pathlib
    │
    ├── chunker.py
    │       ├── read_source_file()
    │       ├── detect_file_type()
    │       ├── chunk_python() ATS analysis
    │       ├── chunk_markdown() Heading analysis
    │       ├── chunk_others() Fixed-size with ovaerlap
    │       ├── binary_files_skip No strategy for binaries  
    │       ├── sturctural sections
    │       └── split_oversized() ->list[Chunk]->indexer.py
    │       max size of 2000 characters
    │       correct relative file path
    │       exact starting/ending char positions
    │       text identical to corresponding part of 
    │         the orig doc
    ├── models.py
    │       └── Chunk objects
    │
    ├── tokenizer.py
    │       └── tokenize()
    │
    ├── BM25S
    │       └── Build index
    │
    └── Save to data/processed/
```

### Models
```bash
BaseModel
│
├── MinimalSource
│   └── Chunk
│
├── UnansweredQuestion
│   └── AnsweredQuestion
│
├── MinimalSearchResults
│   └── MinimalAnswer
│
├── RagDataset
├── StudentSearchResults
└── StudentSearchResultsAndAnswer
```

### Retrieval pipeline

uv run python -m src search "What is LoRA?" --k 5

```bash
cli.py
    │
    ▼
retriever.py
    │
    ├── Load BM25 index
    ├── Load chunks.json
    │
    ├── tokenizer.py
    │       └── Tokenize question
    │
    ├── BM25S
    │       └── Retrieve top-k chunk IDs
    │
    ├── Find corresponding chunk metadata
    │
    └── Return ranked sources
```

### Evaluation pipeline
```bash
cli.py
    │
    ▼
evaluator.py
    │
    ├── Load ground-truth dataset
    ├── Load student search results
    ├── Match question IDs
    ├── Compare file paths
    ├── Calculate IoU
    ├── Calculate Recall@k
    └── Report performance
```
### Answer generation pipeline
```bash
cli.py
    │
    ├── retriever.py
    │       └── Retrieve relevant chunks
    │
    ▼
generator.py
    │
    ├── Construct prompt
    ├── Include retrieved context
    ├── Run Qwen3-0.6B
    └── Generate answer
```

Implementation of the modules in dependency order, starting with the components that other modules need.

| Step | File | Task |
|---:|---|---|
| 1 | `.gitignore` | Exclude datasets, generated files, environments |
| 2 | `pyproject.toml` | Dependencies and configuration |
| 3 | `Makefile` | Mandatory commands |
| 4 | `models.py` | Pydantic data structures |
| 5 | `chunker.py` | Python and Markdown chunking |
| 6 | `tokenizer.py` | Custom tokenization |
| 7 | `indexer.py` | BM25 indexing and persistence |
| 8 | `retriever.py` | BM25 retrieval |
| 9 | `cli.py`, `__main__.py` | Connect indexing and retrieval commands |
| 10 | `evaluator.py` | Recall@k and IoU |
| 11 | — | Test and improve retrieval performance |
| 12 | `generator.py` | Qwen integration |
| 13 | `README.md` | Documentation |
| 14 | — | Final testing and linting |

### Dependencies

| Library | Purpose |
|---|---|
| `pydantic` | Data validation |
| `fire` | CLI |
| `bm25s` | Lexical retrieval |
| `tqdm` | Progress bars |
| `torch` | LLM execution |
| `transformers` | Qwen integration |
| `flake8` | Linting |
| `mypy` | Static type checking |
| `pytest` | Optional unit testing |
