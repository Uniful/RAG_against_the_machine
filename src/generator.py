# generator.py

# Transformers will reuse the downloaded model files
# from the cache.
# This is particularly convenient if you use the same model
# in several AI projects, because you don't need to store
# multiple copies.

"""
Generate grounded answers using a pretrained language model.

Reconstruct retrieved source chunks, construct prompts within
a token budget, and generate answers using Qwen.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import PreTrainedTokenizerBase
from transformers import BatchEncoding

from typing import cast
from pathlib import Path

from src.models import Chunk, MinimalSource
from src.indexer import CORPUS_DIR
from src.chunker import MAX_CHUNK_SIZE

Q_MODEL: str = "Qwen/Qwen3-0.6B"
MAX_INPUT_TOKENS: int = 4096  # max tokens allowed in the prompt
MAX_NEW_TOKENS: int = 128  # max tokens Qwen is allowed to generate


# outside of Generator class, cos no need for
# self.model, self.tokenizer or self.device
# It is an independent operation
# that we can also test without loading Qwen.
def reconstruct_chunks(
    sources: list[MinimalSource],
    corpus_dir: Path = CORPUS_DIR,
) -> list[Chunk]:
    """
    Reconstruct and validate chunks from saved source locations.
    Resolve source paths, verify that files belong to the corpus,
    and extract text using the stored character indices.

    Args:
        sources: Retrieved source locations to reconstruct.
        corpus_dir: Root directory of the original source corpus.

    Returns:
        List of reconstructed chunks in the original retrieval order.

    Raises:
        ValueError: If a source is outside the corpus, has an invalid
            character span, or exceeds the maximum chunk size.
        FileNotFoundError: If a source file does not exist.
        OSError: If a source file cannot be read.
        UnicodeDecodeError: If a source cannot be decoded as UTF-8.
    """
    chunks: list[Chunk] = []
    # resolve() - converts relative path to absolute
    # resolves symbolic links (../.)
    corpus_root: Path = corpus_dir.resolve()
    for source in sources:
        path: Path = Path(source.file_path)
        resolved_path: Path = path.resolve()
        if not resolved_path.is_relative_to(corpus_root):
            raise ValueError(f"Source outside corpus: {path}")
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Source file not found: {path}")

        text: str = resolved_path.read_text(encoding="utf-8")  # same encoding!
        start: int = source.first_character_index
        end: int = source.last_character_index
        if not 0 <= start < end <= len(text):
            raise ValueError(f"Invalid source span in {path}")
        if end - start > MAX_CHUNK_SIZE:
            raise ValueError(f"Source exceeds max chunk size: {path}")

        chunk: Chunk = Chunk(
            file_path=source.file_path,
            first_character_index=start,
            last_character_index=end,
            text=text[start:end],
        )
        chunks.append(chunk)
    return chunks


class Generator:
    """Generate natural-language answers from retrieved context.

    Use a pretrained causal language model to generate answers
    from prompts constructed within a configurable token budget.

    Attributes:
        device: PyTorch device used for model inference.
        tokenizer: Hugging Face tokenizer for the language model.
        model: Pretrained causal language model.
    """

    def __init__(self, qwen: str = Q_MODEL) -> None:
        """
        Load the tokenizer and language model.
        Select CUDA when available, otherwise use the CPU.
        Move the model to the selected device and enable evaluation mode.

        Args:
            qwen: Hugging Face model identifier or local model path.

        Raises:
            OSError: If the tokenizer or model cannot be loaded.
            RuntimeError: If model initialization or device placement fails.
        """
        # selects device, cuda allows PyTorch to use NVIDIA GPU
        # on minimac we expect model to run on the CPU
        # instruction about where computations should take place (cpu)
        # uv run python -c "import torch; print(torch.cuda.is_available())"
        # False
        # torch.device: PyTorch object representing the computational
        # device on which we want to perform calculations
        self.device: torch.device
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        # LLM model tokenizer (Hugging Face not bm25!)
        # make input for qwen, numerical token IDs
        self.tokenizer: PreTrainedTokenizerBase = (
            AutoTokenizer.from_pretrained(qwen)
        )

        # loads pretrained model
        # PyTorch loads the learned numerical values into tensors
        # CausalLM that predicts next token based on the preceding ones
        self.model = AutoModelForCausalLM.from_pretrained(qwen)

        # places model's parameters on the selected computational device
        # moves the model's parameters and buffers into the memory
        # associated with the selected device
        self.model.to(self.device)  # type: ignore[arg-type]

        # PyTorch models have two modes:
        # model.eval() - disabling training behaviour
        # model.train()
        # we are not training qwen, we are performing inference, using
        # already trained model
        self.model.eval()  # type: ignore[no-untyped-call]

    # count_tokens uses the same chat template parameters
    # as our generate() method - thus we count not only
    # the tokens in our prompt but also the special tokens created
    # by Qwen's chat template.
    def count_tokens(self, prompt: str) -> int:
        """
        Count prompt tokens including chat template tokens.
        Apply the same chat template configuration used during generation
        to include special tokens in the token count.

        Args:
            prompt: Input prompt to tokenize.

        Returns:
            Total number of tokens in the formatted model input.
        """
        messages: list[dict[str, str]] = [
            {"role": "user", "content": prompt}
        ]
        inputs: BatchEncoding = cast(
            BatchEncoding,
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt"
            )
        )
        token_count: int = inputs["input_ids"].shape[1]
        return token_count

    def build_prompt(self, question: str, chunks: list[Chunk]) -> str:
        """
        Construct a prompt using the retrieved context
        and that fits within the token budget.
        Combine the question, instructions, and retrieved source chunks.
        Remove chunks from the end of the ranked list until the prompt
        fits within MAX_INPUT_TOKENS. Preserve the original chunk list.

        Args:
            question: Question to answer.
            chunks: Retrieved source chunks ranked by relevance.

        Returns:
            Formatted prompt containing instructions, context, and question.

        Raises:
            ValueError: If the prompt exceeds the token budget even
                after removing all source chunks.
        """
        selected_chunks: list[Chunk] = chunks.copy()
        # loop to check/shorten prompt to the max_input_token limit
        # for Qwen model - token budget:
        while True:
            context_parts: list[str] = []
            # for generation, we mainly need file_path and text
            for chunk in selected_chunks:
                context_parts.append(
                    f"Source: {chunk.file_path}\n"
                    f"{chunk.text}"
                )
            # combines all retrieved chunks into 1 string,
            # separated by empty lines:
            context: str = "\n\n".join(context_parts)

            prompt: str = (
                "You are an assistant answering questions about vLLM.\n"
                "Answer the question using the provided context.\n"
                "Be concise and accurate.\n"
                "If the context does not contain enough information, "
                "say that you do not know.\n\n"
                f"Context:\n{context}\n\n"
                f"Question: {question}"
            )

            token_count: int = self.count_tokens(prompt)
            print(
                f"Selected chunks: {len(selected_chunks)}/{len(chunks)}, "
                f"Tokens: {token_count}/{MAX_INPUT_TOKENS}"
            )
            if token_count <= MAX_INPUT_TOKENS:
                return prompt
            if not selected_chunks:
                raise ValueError("Question exceeds token budget")
            selected_chunks.pop()  # chunks out the least relevant chunk
        # return prompt  # not reachable anyway

    def generate(self, prompt: str) -> str:
        """Generate an answer using the language model.
        Takes our constructed prompt, prepares it for Qwen,
        generates new tokens and converts them back into readable text.
        Apply the model's chat template, validate the input token count,
        and perform inference using greedy decoding. Decode only the
        newly generated tokens, excluding the original prompt.

        Args:
            prompt: Formatted prompt containing the question and context.

        Returns:
            Generated answer with surrounding whitespace removed.

        Raises:
            ValueError: If the input exceeds the maximum token budget.
            RuntimeError: If model inference fails.
        """
        # Qwen is a conversational model. It understands messages
        # with different roles, such as system, user and assistant.
        # Our prompt is user's message.
        messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]

        # BatchEncoding is a Hugging Face class that behaves like a dict
        # but provides additional functionality, such as .to(device).
        inputs: BatchEncoding = cast(
            BatchEncoding,
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt"
            )
        )

        # e.g. tokenizer returns a 2D tensor:
        # inputs["input_ids"] contain tensor([[151644, 872, 198, 2345, 5678]])
        # its shape is torch.Size([1, 5]) - shape[0] = 1, shape[1] = 5
        input_length: int = inputs["input_ids"].shape[1]  # nb of tokens

        if input_length > MAX_INPUT_TOKENS:
            raise ValueError(
                f"Prompt contains {input_length} tokens. "
                f"Maximum allowed: {MAX_INPUT_TOKENS}. "
                "Reduce the number of retrieved sources."
            )

        # Both, model parameters and input tensors,
        # must be on the same device
        inputs = inputs.to(self.device)

        # inference
        with torch.inference_mode():  # disable gradient tracking, overhead
            outputs: torch.Tensor = self.model.generate(
                **inputs,  # unpack dict into keyword arguments
                max_new_tokens=MAX_NEW_TOKENS,  # generate max 128 new tokens
                do_sample=False  # select tokens deterministically over random
            )

        # extract only the answer, not original input tokens
        generated_tokens: torch.Tensor = outputs[0][input_length:]

        # decoding = reverse of tokenisation
        # Text → Token IDs → Model → New token IDs → Text
        answer: str = cast(
            str,
            self.tokenizer.decode(
                generated_tokens,
                skip_special_tokens=True
            )
        )

        return answer.strip()
