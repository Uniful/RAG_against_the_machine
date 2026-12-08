# generator.py

# Transformers will reuse the downloaded model files 
# from the cache.
# This is particularly convenient if you use the same model 
# in several AI projects, because you don't need to store 
# multiple copies.
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "Qwen/Qwen3-0.6B"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    local_files_only=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    local_files_only=True,
)