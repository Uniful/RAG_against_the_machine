# External resources
VLLM_VERSION := 0.10.1
VLLM_URL := https://github.com/vllm-project/vllm/archive/refs/tags/v$(VLLM_VERSION).zip
# VLLM_DIR := vllm-$(VLLM_VERSION)
VLLM_DIR := data/raw/vllm-$(VLLM_VERSION)

MODEL_ID := Qwen/Qwen3-0.6B

# CLI arguments - uncomment only one
# or override arguments directly from the terminal:
# make run ARGS="index --max_chunk_size 2000"

# ARGS = --help

# Indexing
ARGS = index --max_chunk_size 1000

# Single search
# ARGS = search "How to configure the OpenAI server?" --k 5

# Search code dataset
# ARGS = search_dataset \
	--dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json \
	--k 5 \
	--save_directory data/output/search_results/UnansweredQuestions

# Search documentation dataset
# ARGS = search_dataset \
	--dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
	--k 5 \
	--save_directory data/output/search_results/UnansweredQuestions

# Evaluate code
# ARGS = evaluate \
	--student_search_results_path data/output/search_results/UnansweredQuestions/dataset_code_public.json \
	--dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json

# Evaluate documentation
# ARGS = evaluate \
	--student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
	--dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json

# Single answer
# ARGS = answer "What hardware platforms does vLLM support?" --k 5

# Answer code dataset
# ARGS = answer_dataset \
	--student_search_results_path data/output/search_results/UnansweredQuestions/dataset_code_public.json \
	--save_directory data/output/search_results_and_answer/UnansweredQuestions

# Answer documentation dataset
# ARGS = answer_dataset \
	--student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
	--save_directory data/output/search_results_and_answer/UnansweredQuestions

install:
	@echo "Installing dependencies..."
	uv sync --locked
# --locked: install the dependencies exactly as
# specified in uv.lock, without changing the lockfile

download-vllm:
	@mkdir -p data/raw
	@if [ -d "$(VLLM_DIR)" ]; then \
		echo "vLLM source already exists."; \
	else \
		curl -fL "$(VLLM_URL)" -o data/raw/vllm.zip && \
		unzip -q data/raw/vllm.zip -d data/raw && \
		rm data/raw/vllm.zip; \
	fi
# -p  parent
# -d  directory
# -f  -- fail  fail when the server returns an HTTP error such as 404
# -L  -- location  follow HTTP redirects
# -o  -- output  save the downloaded content to a specified file
# unzip -q  -- quiet  suppress output messages
# unzip -d  -- directory  extract files into the specified directory
# && executes the next command only if the previous command was successful
# fi end of if statement

download-model:
	uvx --from huggingface-hub hf download $(MODEL_ID)
# download Qwen model from Hugging Face Hub using uvx command
# command uses the official Hugging Face CLI in an isolated
# environment, without requiring us to add another dependency 
# to our project.
# By default, model is downloaded into the Hugging Face cache:
# ~/.cache/huggingface/hub/

download-data: download-vllm download-model

run:
	@echo "Running the main script..."
	uv run python -m src $(ARGS)

debug:
	@echo "Running in debug mode..."
	uv run python -m pdb -m src $(ARGS)

test:
	@echo "Running tests..."
	uv run python -m pytest -v
# --basetemp argument specifies the base dir for temp test files
# pytest clears that directory at the beginning of each test run
# e.g. 4_2_rag/.pytest_tmp/test_negative_k0
# configurated in pyproject.toml file

test-retrieval:
	bash scripts/test_retrieval.sh

clean:
	@echo "Removing temporary files and caches..."
	find src tests -type d -name "__pycache__" -prune -exec rm -rf {} +
	rm -rf .mypy_cache
	rm -rf .pytest_cache
	rm -rf .pytest_tmp
# src tests | Directories in which to search
# -type d | Search for directories only
# -name "__pycache__" | Match this directory name
# -prune | Do not descend into matching directories
# -exec | Execute a command on the results
# rm -rf | Remove directories recursively, without confirmation
# {} | Represents the found paths
# + | Pass multiple found paths to a single command invocation when possible

fclean: clean
	@echo "Removing generated data and virtual environment..."
	rm -rf data/processed/bm25_index
	rm -f data/processed/chunks.json
	rm -rf data/output/search_results
	rm -rf data/output/search_results_and_answer
	rm -f data/output/search.json
	rm -f data/output/answer.json
	rm -rf .venv

re: fclean
	$(MAKE) install

lint:
	@echo "Running flake8..."
	uv run flake8 .
	@echo "Running mypy..."
	uv run mypy .
# moving flags into pyproject.toml file, 
# ensures that the same mypy configuration is applied 
# whenever you run mypy, not just through Makefile

lint-strict:
	@echo "Running flake8..."
	uv run flake8 .
	@echo "Running mypy --strict..." 
	uv run mypy --strict .

.PHONY: install run debug test test-retrieval clean fclean re \
	lint lint-strict download-vllm download-model download-data
