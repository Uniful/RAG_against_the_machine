# External resources
VLLM_VERSION := 0.10.1
VLLM_URL := https://github.com/vllm-project/vllm/archive/refs/tags/v$(VLLM_VERSION).zip
# VLLM_DIR := vllm-$(VLLM_VERSION)
VLLM_DIR := data/raw/vllm-$(VLLM_VERSION)

MODEL_ID := Qwen/Qwen3-0.6B

install:
	@echo "Installing dependencies..."
	uv sync
# 	uv sync --locked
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
	uv run python -m src

debug:
	@echo "Running in debug mode..."
	uv run python -m pdb -m src			# finish

test:
	@echo "Running tests..."
	uv run python -m pytest -v

clean:
	@echo "Cleaning up cache..."

fclean: clean

lint:
	@echo "Running flake8..."
	uv run flake8 .
	@echo "Running mypy..."
	uv run mypy .
# moving flags into project.toml file, 
# ensures that the same mypy configuration is applied 
# whenever you run mypy, not just through Makefile

lint-strict:

.PHONY: install run debug clean fclean lint lint-strict download-vllm download-model

