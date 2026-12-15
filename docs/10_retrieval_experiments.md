| Experiment | Chunk size | Overlap | Tokenizer | Docs R@5 | Code R@5 |
|---|---:|---:|---|---:|---:|
| 01 — Baseline | 2000 | Up to 200 | Custom | 78.0% | 64.6% |
| 02 — Pending | | | | | |
| 03 — Pending | | | | | |


### Comparing list[MinimalSource] from our search_dataset

 % ./moulinette evaluate_student_search_results \  
    data/output/search_results/UnansweredQuestions/  dataset_docs_public.json \  
    data/datasets/AnsweredQuestions/dataset_docs_public.json \
    --k 5 \  
    --max_context_length 2000  

Using questions' ids and compare their sources:  
A correct source counts as found when:  
- The file path matches exactly.
- The intersection over union (IoU) of the character ranges is at least 0.05.  
Recall@k is the proportion of expected sources found among the top-k retrieved sources for a question.
  

```bash
StudentSearchResults                 RagDataset
        │                                │
        ▼                                ▼
MinimalSearchResults               AnsweredQuestion
        │                                │
        ├── question_id ◄───────────────► question_id
        │                                │
        ▼                                ▼
retrieved_sources                     sources
        │                                │
        ▼                                ▼
list[MinimalSource] ◄─────────────► list[MinimalSource]
                    comparison
```

example:
```bash
Expected source:        [1000 ────────── 2000]
Retrieved source: [500 ────────── 1500]
                         └───────┘
                          overlap


intersection = 500
union = 1500

iou = 500 / 1500
# 0.3333
```

Since 0.3333 >= 0.05, this is a successful match, provided the file paths are identical.  