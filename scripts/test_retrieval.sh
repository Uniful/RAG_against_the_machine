#!/bin/bash

# run this bash script in terminal:
# bash scripts/test_retrieval.sh

# stop if a command fails
set -e

CHUNK_SIZE=1000
K=5

UNANSWERED="data/datasets/UnansweredQuestions"
ANSWERED="data/datasets/AnsweredQuestions"
OUTPUT="data/output/search_results/UnansweredQuestions"

# 1. Build index

echo "=== INDEXING ==="
uv run python -m src index --max_chunk_size "$CHUNK_SIZE"


# 2. Search code dataset

echo "=== SEARCH CODE ==="
uv run python -m src search_dataset \
    --dataset_path "$UNANSWERED/dataset_code_public.json" \
    --k "$K" \
    --save_directory "$OUTPUT"


# 3. Search documentation dataset

echo "=== SEARCH DOCS ==="
uv run python -m src search_dataset \
    --dataset_path "$UNANSWERED/dataset_docs_public.json" \
    --k "$K" \
    --save_directory "$OUTPUT"


# 4. Moulinette - code

echo "=== MOULINETTE CODE ==="
./moulinette evaluate_student_search_results \
    "$OUTPUT/dataset_code_public.json" \
    "$ANSWERED/dataset_code_public.json" \
    --k "$K" \
    --max_context_length 2000


# 5. Our evaluation - code

echo "=== EVALUATE CODE ==="
uv run python -m src evaluate \
    --student_search_results_path "$OUTPUT/dataset_code_public.json" \
    --dataset_path "$ANSWERED/dataset_code_public.json"


# 6. Moulinette - documentation

echo "=== MOULINETTE DOCS ==="
./moulinette evaluate_student_search_results \
    "$OUTPUT/dataset_docs_public.json" \
    "$ANSWERED/dataset_docs_public.json" \
    --k "$K" \
    --max_context_length 2000


# 7. Our evaluation - documentation

echo "=== EVALUATE DOCS ==="
uv run python -m src evaluate \
    --student_search_results_path "$OUTPUT/dataset_docs_public.json" \
    --dataset_path "$ANSWERED/dataset_docs_public.json"