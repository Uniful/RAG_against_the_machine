
```bash
cli.evaluate()
    │
    ├── Load StudentSearchResults
    ├── Load RagDataset
    │
    ▼
evaluate_dataset()
    │
    ├── Create dictionary indexed by question_id
    │
    └── For each question and each k:
            │
            ▼
        recall_at_k()
            │
            └── Compare expected and retrieved sources
                    │
                    ▼
                sources_match()
                    │
                    ├── Compare file paths
                    │
                    ▼
                calculate_iou()
    │
    ▼
Average recall values
    │
    ▼
Return dict[int, float]
    │
    ▼
CLI prints results
```

| Chunk size | Overlap | Docs R@1 | Docs R@3 | **Docs R@5** | Code R@1 | Code R@3 | **Code R@5** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 50 | 60% | 74% | 78% | 38.4% | 56.6% | 64.6% |
| 1000 | 100 | 57% | 74% | **80%** | **48.5%** | 58.6% | 63.6% |
| **1500** | **150** | **60%** | **76%** | **80%** | 43.4% | 63.6% | **67.7%** |
| 2000 | 200 | 58% | 76% | 79% | 45.5% | 63.6% | **71.7%** |
| Required | | | | **80%** | | | **50%** |



| Parameter | Value |
|---|---|
| Maximum chunk size | 1500 |
| Maximum overlap | 150 |
| Indexed files | 2737 |
| Generated chunks | 25,327 |
| Indexing time | 15.41 seconds |
| Retrieval algorithm | BM25 Lucene |
| BM25 k1 | 1.5 |
| BM25 b | 0.75 |
| Tokenizer | Our custom tokenizer |
| Docs Recall@5 | 80% |
| Code Recall@5 | 67.7% |

| Technique | Purpose |
|---|---|
| Identifier-aware tokenization | Understand Python naming conventions |
| Filename enrichment | Provide additional document context |
| Stopword filtering | Reduce irrelevant linguistic noise |
| Stemming | Recognize different forms of related words |
| BM25 | Rank chunks according to relevance |
| Structural chunking | Preserve meaningful code and documentation sections |