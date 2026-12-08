# Recall@k and Intersection over Union (IoU)

## 1. Ground truth

Ground truth is the known correct result against which we compare our retrieval results. The answered datasets provide reference sources.

Example question: How do I dynamically load a LoRA adapter?

Illustrative reference source:

```json
{
    "file_path": "data/raw/vllm-0.10.1/docs/features/lora.md",
    "first_character_index": 1000,
    "last_character_index": 1500
}
```

The search engine independently retrieves relevant chunks. Evaluation compares those chunks with the reference sources.

## 2. Recall@k

`k` is the number of highest-ranking results considered.

If a question has one correct source and it is ranked third:

| Metric | Recall |
|---|---:|
| Recall@1 | 0 |
| Recall@2 | 0 |
| Recall@3 | 1 |
| Recall@5 | 1 |

For multiple correct sources:

```text
Recall@k = number of correct sources found in top k / number of correct sources
```

If there are three expected sources and the top five results find two of them, Recall@5 = 2/3 = 66.7%. The denominator is three, not five.

## 3. Dataset recall

Imagine ten questions, each with one correct source:

| Question | Correct source rank | Recall@5 |
|---|---:|---:|
| Q1 | 1 | 1 |
| Q2 | 3 | 1 |
| Q3 | 2 | 1 |
| Q4 | 8 | 0 |
| Q5 | 5 | 1 |
| Q6 | 1 | 1 |
| Q7 | 4 | 1 |
| Q8 | Not found | 0 |
| Q9 | 2 | 1 |
| Q10 | 3 | 1 |

Recall@5 = 8/10 = 80%.

For a dataset with multiple sources per question, calculate each question's recall and average the results. Increasing k cannot decrease recall for a fixed ranking, but may introduce irrelevant context for the LLM.

## 4. Mandatory project requirements

According to Chapter VII of the subject:

| Dataset | Minimum Recall@5 |
|---|---:|
| Documentation | 80% |
| Source code | 50% |

A correct source counts as found when the retrieved source has the exact same file path and an IoU of at least 0.05. Exact character boundaries are not required. The maximum retrieved source length is 2,000 characters.

## 5. Intersection over Union (IoU)

IoU measures how much two character ranges overlap relative to their combined coverage.

```text
Ground truth:          [1000----------------1500)
Retrieved:     [800----------------1300)
Intersection:          [1000-------1300)
Union:         [800-------------------------1500)
```

The examples use half-open character ranges, as in Python slicing: start included, end excluded.

```text
IoU = length of intersection / length of union
```

### Intersection

```python
intersection_start = max(1000, 800)  # 1000
intersection_end = min(1500, 1300)   # 1300
intersection = intersection_end - intersection_start  # 300
```

### Union

```python
ground_truth_length = 1500 - 1000  # 500
retrieved_length = 1300 - 800     # 500
union = ground_truth_length + retrieved_length - intersection  # 700
```

Subtract the intersection so that the overlapping region is not counted twice.

### Result

```python
iou = 300 / 700  # 0.42857142857142855
```

IoU = 42.9%, comfortably above the required 5%, assuming the file path matches.

## 6. IoU implementation

```python
def calculate_iou(
    start1: int,
    end1: int,
    start2: int,
    end2: int
) -> float:
    intersection = max(
        0,
        min(end1, end2) - max(start1, start2)
    )
    union = (
        (end1 - start1)
        + (end2 - start2)
        - intersection
    )
    if union <= 0:
        return 0.0
    return intersection / union
```

`max(0, ...)` prevents a negative intersection when the ranges do not overlap. This educational function assumes valid character ranges.

```python
print(calculate_iou(1000, 1500, 800, 1300))
print(calculate_iou(1000, 1500, 1000, 1500))
print(calculate_iou(1000, 1500, 2000, 2500))
```

Output:

```text
0.42857142857142855
1.0
0.0
```

## 7. Why the file path matters

| Expected file | Retrieved file | IoU | Match? |
|---|---|---:|---|
| lora.md | lora.md | 0.43 | Yes |
| lora.md | lora.md | 1.00 | Yes |
| lora.md | lora.md | 0.03 | No |
| lora.md | engine.py | 1.00 | No |

The actual comparison uses the full exact corpus path, not merely the filename.

```python
def is_match(expected, retrieved) -> bool:
    if expected.file_path != retrieved.file_path:
        return False
    iou = calculate_iou(
        expected.first_character_index,
        expected.last_character_index,
        retrieved.first_character_index,
        retrieved.last_character_index
    )
    return iou >= 0.05
```

## 8. Combining Recall@k and IoU

```python
def recall_at_k(expected, retrieved, k: int) -> float:
    found = 0
    for source in expected:
        for result in retrieved[:k]:
            if is_match(source, result):
                found += 1
                break
    if not expected:
        return 0.0
    return found / len(expected)
```

The `break` ensures that several retrieved chunks matching the same expected source do not count that source multiple times. The retrieved list must already be ranked. Returning zero for an empty reference list is an illustrative design choice; verify edge-case conventions when implementing the actual evaluator.

## 9. Improving retrieval quality

Example experiments (hypothetical scores, not measured results):

| Experiment | Docs Recall@5 | Code Recall@5 |
|---|---:|---:|
| Fixed-size chunks | 65% | 32% |
| Structure-based chunks | 74% | 44% |
| Add overlapping chunks | 79% | 48% |
| Preserve complete identifiers | 84% | 56% |
| Tune BM25 parameters | 87% | 60% |

Change one factor at a time and compare the results. This allows us to make decisions based on measured retrieval quality rather than guesses.

## 10. Our evaluation command

The subject requires our own evaluation command for development:

```bash
uv run python -m src evaluate --student_search_results_path <path> --dataset_path <path>
```

The official recall is calculated by the provided moulinette executable. Our solution must not import or call the moulinette.

Evaluation concerns retrieval quality, so we can test it without Qwen.

## 11. Key points to remember

- Recall@k measures how many expected sources were found among the top k results.
- IoU measures overlap between character ranges, not semantic similarity.
- A match requires the exact file path and IoU >= 0.05.
- Preserve original character offsets during chunking.
- Count each expected source at most once.
- Mandatory Recall@5: documentation >= 80%; code >= 50%.

Source for project requirements: *RAG against the machine*, subject version 2.0, Chapters VI and VII. All numerical examples and Python snippets here are educational, not final project code.
