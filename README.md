*This project has been created as part of the 42 curriculum by <login>.*

# RAG against the machine

## Description

A Retrieval-Augmented Generation (RAG) system that answers questions about the vLLM 0.10.1 codebase. It retrieves relevant code and documentation using BM25 and generates grounded answers with Qwen/Qwen3-0.6B. Search results and answers are saved as structured JSON with source file paths and character offsets.

## Instructions

Requirements: Python 3.12+, uv and Make. Run all commands from the repository root.

```bash
make install
make download-vllm
make download-model
```

Place the supplied public datasets in `data/datasets/AnsweredQuestions/` and `data/datasets/UnansweredQuestions/`. The vLLM corpus must be in `data/raw/vllm-0.10.1/`. The model must be available in the local Hugging Face cache before generation.

```bash
make lint   # flake8 and mypy
make test   # pytest (local development tests, if included)
```

## System architecture

The Fire CLI coordinates indexing, retrieval, generation and evaluation.
Pydantic models are shared across the modules, and tqdm reports batch progress.

```text
                      __main__.py
                           │
                           ▼
                         cli.py
                           │
        ┌──────────┬───────┴────────┬────────────┐
        ▼          ▼                ▼            ▼
    indexer.py  retriever.py   generator.py  evaluator.py
        │          │
        ├──────────┼──────► tokenizer.py
        ▼
    chunker.py
```

The indexer persists the BM25 index and chunk metadata; the retriever loads
both. The generator also reads the original corpus for batch reconstruction.
All processing modules use the shared data structures in `models.py`.

### Indexing pipeline

`uv run python -m src index --max_chunk_size 2000`

```text
cli.py → indexer.py: build_index()
    │
    ├── discover_files(): find supported corpus files
    ├── collect_chunks()
    │   └── chunker.py: chunk_file()
    │       ├── Read UTF-8 text; skip unreadable or binary content
    │       ├── chunk_python(): AST-based segmentation
    │       ├── chunk_markdown(): heading-based segmentation
    │       └── split_span(): size-limited splitting with overlap
    │           └── list[Chunk]
    └── save_index()
        ├── tokenizer.py: tokenize(filename + text)
        ├── BM25S: build lexical index
        └── data/processed/
            ├── bm25_index/
            └── chunks.json
```

### Retrieval pipeline

`uv run python -m src search "What is LoRA?" --k 5`

```text
cli.py → retriever.py
    ├── Load BM25 index and chunks.json
    ├── Validate question and k
    ├── tokenizer.py: tokenize(question)
    ├── BM25S: retrieve top-k document IDs and scores
    ├── Map IDs to Chunk objects in relevance order
    └── retrieve_question(): convert to MinimalSearchResults
        └── cli.py: save StudentSearchResults as JSON
```

### Answer generation pipeline

```text
cli.py
    ├── answer: retrieve ranked chunks with retriever.py
    └── answer_dataset: load saved retrieval JSON
        └── reconstruct_chunks(): validate and read source spans
                       │
                       ▼
                  generator.py
                       ├── build_prompt(): combine question and context
                       ├── count_tokens(): include chat template tokens
                       ├── Remove lowest-ranked chunks if over budget
                       ├── generate(): Qwen3-0.6B inference
                       └── Decode newly generated tokens
                                   │
                                   ▼
              cli.py: save StudentSearchResultsAndAnswer as JSON
```

### Evaluation pipeline

```text
cli.py
    ├── Load and validate ground-truth dataset
    ├── Load and validate student search results
    ▼
evaluator.py: eval_dataset()
    ├── Match question IDs
    ├── recall_at_k()
    │   └── sources_match()
    │       ├── Compare file paths
    │       └── calculate_iou(): compare character spans
    ├── Average recall across evaluated questions
    └── Return metrics to CLI for reporting
        └── Optional analyze_failures() with --verbose
```

### Pydantic models

```text
BaseModel
│
├── MinimalSource
│   └── Chunk
├── UnansweredQuestion
│   └── AnsweredQuestion
├── MinimalSearchResults
│   └── MinimalAnswer
├── RagDataset
├── StudentSearchResults
└── StudentSearchResultsAndAnswer
```

## Chunking strategy

- Python: AST-based segmentation at top-level function and class definitions, including decorators.
- Markdown: heading-based segmentation, respecting fenced code blocks.
- Other supported text files and oversized segments: character-based splitting with overlap.

The default and maximum chunk size is 2000 characters, with overlap capped at 10% of the configured size (up to 200 characters). Each chunk retains its original file path and start/end character offsets.

## Retrieval method

BM25 (Lucene variant, k1=1.5, b=0.75) ranks chunks using term frequency, inverse document frequency and document length normalization. Tokenization includes lowercasing, snake_case and CamelCase splitting, stop-word removal and English stemming. File names are included in indexed text to improve code retrieval. The top k chunks are returned in relevance order.

## Performance analysis

Public benchmark on an Ubuntu Mac mini with 8 GB RAM and a mechanical HDD, using 2000-character chunks and k=5:

| Metric | Documentation | Code |
|---|---:|---:|
| Questions | 100 | 99 |
| Recall@1 | 67.0% | 49.5% |
| Recall@3 | 83.0% | 69.7% |
| Recall@5 | 85.0% | 76.8% |
| Required Recall@5 | 80% | 50% |

- Indexing: 2,737 files, 21,272 chunks, 19.43 seconds (limit: 300 seconds).
- Retrieval: 199 questions in 36.43 seconds initially and 10.08 seconds on repeated runs, including index loading and JSON output (target: 200 questions within 90 seconds).
- Recall uses matching file paths and character-span IoU >= 0.05. The independent evaluator matches the supplied moulinette on both public datasets.
- All 107 local unit tests passed.

These measurements describe the public datasets, not unseen questions. Generation is slower on CPU and is not included in retrieval timings.

## Design decisions

BM25 was chosen for efficient local retrieval without embeddings. Experiments with chunk sizes from 500 to 2000 characters and tokenizer improvements informed the final configuration. The 2000-character default achieves both public recall targets with fewer chunks than the 1500-character alternative.

Generation uses deterministic decoding, a 4096-token input budget and up to 128 new tokens. Lower-ranked chunks are removed when the prompt exceeds the budget. Batch generation reconstructs and validates saved source spans against the corpus.

## Challenges faced

- Low initial recall: improved identifier tokenization, filename indexing, stop-word filtering and stemming.
- Long prompts: implemented token-aware context reduction.
- Limited hardware memory: used CPU-only PyTorch and reduced installation concurrency.
- Invalid inputs and source spans: added validation, CLI error handling and unit tests.

## Example usage

```bash
# Build the index (default: 2000 characters)
uv run python -m src index

# Retrieve sources for one question
uv run python -m src search "How does LoRA work?" --k 5

# Retrieve sources for a dataset
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 5 --save_directory data/output/search_results/UnansweredQuestions

# Generate one answer
uv run python -m src answer "How does LoRA work?" --k 5

# Generate answers from saved retrieval results
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions

# Evaluate retrieval against ground truth
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

Use `uv run python -m src --help` for CLI help. The corpus must remain unchanged between indexing and answer generation.

## Resources

### Corpus and retrieval

- [vLLM documentation (v0.10.1)](https://docs.vllm.ai/en/v0.10.1/)
- [BM25S — GitHub repository](https://github.com/xhluca/bm25s)
- [BM25S — Hugging Face blog](https://huggingface.co/blog/xhluca/bm25s)
- [Introduction to Information Retrieval — Stanford](https://nlp.stanford.edu/IR-book/)
- [Python AST](https://docs.python.org/3/library/ast.html)

### Language model and generation

- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/)

### Development tools and libraries

- [Pydantic](https://docs.pydantic.dev/)
- [uv](https://docs.astral.sh/uv/)
- [Python Fire](https://github.com/google/python-fire)
- [tqdm](https://tqdm.github.io/)
- [pytest](https://docs.pytest.org/)
- [GitHub CLI](https://cli.github.com/)

### AI usage

ChatGPT was used as a learning and coding assistant throughout the project: explaining RAG, BM25, AST segmentation, tokenization, IoU and recall; proposing architecture and drafting code for the pipeline, CLI and tests; assisting with debugging, dependency installation, retrieval experiments, prompt construction and README preparation. I integrated the code, ran tests and benchmarks locally, and reviewed the implementation and technical choices through iterative discussion.
