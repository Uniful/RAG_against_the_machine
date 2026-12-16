```BASH
Question + Retrieved chunks
            │
            ▼
     Construct prompt
            │
            ▼
      Tokenize prompt
            │
            ▼
      Qwen generation
            │
            ▼
       Decode answer
```
```bash
Question + Retrieved context
             │
             ▼
      Pretrained Qwen
             │
             ▼
           Answer


Question
    │
    ▼
Retriever (BM25)
    │
    ▼
5 relevant chunks
    │
    ▼
Generator.build_prompt()
    │
    ▼
Generator.generate()
    │
    ▼
Answer
```

| Term | Full name | Meaning |
|---|---|---|
| CPU | Central Processing Unit | General-purpose processor of your computer |
| GPU | Graphics Processing Unit | Processor designed to perform many calculations in parallel |
| NVIDIA | Company name | Manufacturer of GPUs, particularly popular for AI |
| CUDA | Compute Unified Device Architecture | NVIDIA's technology allowing software to perform computations on compatible NVIDIA GPUs |

| Instruction | Responsibility |
|---|---|
| `torch.cuda.is_available()` | Check GPU availability |
| `torch.device()` | Represent the selected computational device |
| `from_pretrained()` | Load the pretrained model |
| `model.to(device)` | Place model parameters and buffers on the selected device |
| `model.eval()` | Switch the model to evaluation behaviour |
| `torch.inference_mode()` | Disable gradient tracking and related overhead during inference |

### Understand the differences between search() and answer()
| `search()` | `answer()` |
|---|---|
| Loads Retriever | Loads Retriever |
| Creates UnansweredQuestion | Creates UnansweredQuestion |
| Retrieves sources | Retrieves complete chunks |
| — | Loads Generator |
| — | Constructs prompt |
| — | Generates answer |
| Creates MinimalSearchResults | Creates MinimalAnswer |
| Creates StudentSearchResults | Creates StudentSearchResultsAndAnswer |
| Saves JSON | Saves JSON |

### budget protection

ensures that we do not send more tokens to Qwen than it can handle, and helps us control memory consumption and computation time.  

Imagine someone run this command, asking for 100 chunks... to many...:  
```bash
uv run python -m src answer "How does vLLM work?" --k 100  
```
Our retriever could return 100 chunks, containing up to 200,000 characters.  
Such a large prompt could cause excessive memory consumption, very slow inference or exceed the model's context window.  

#### What is a token budget?  
Managing the token budget is therefore part of **scalability, performance optimisation, cost management and application reliability**.

| Limit | Value | Defined by |
|---|---:|---|
| Qwen3-0.6B standard context window | 32,768 tokens | Model architecture/configuration |
| Our maximum input tokens | 4,096 tokens | Us, as developers |
| Our maximum generated tokens | 128 tokens | Us, as developers |

Every language model has a maximum context window — the number of tokens it can process in one sequence.
Our Qwen3-0.6B supports a context window of 32,768 tokens in its standard configuration
(btw The choice of powers of two is a common computing convention).  

This includes everything:  

| Component | Example number of tokens |
|---|---:|
| Instructions | 60 |
| Question | 20 |
| Retrieved chunks | 2,500 |
| Special chat template tokens | 20 |
| Generated answer | 128 |
| **Total** | **2,728** |

btw, a maximum of 10,000 characters of retrieved text (max_chunk_size = 2000) if not 10,000 tokens.

The exact number of tokens depends on the tokenizer and the content. Python code and ordinary English text can have different token densities.

#### Why not use all 32,768 tokens?  
Because the fact that a model supports a certain context length does not mean that using the entire capacity is desirable.  

A longer input generally means:
- More computation during the initial processing of the prompt.
- More memory for the attention mechanism and KV cache.
- Longer inference time.
- Potentially more irrelevant information that distracts the model.
In RAG, our objective is not to provide as much information as possible. It is to provide as much relevant information as necessary.  

### options to protect:
| Approach | Advantage | Disadvantage |
|---|---|---|
| Reject oversized prompt | Simple and safe | No answer generated |
| Automatically truncate tokens | Easy to implement | May remove important information |
| Remove lowest-ranked chunks until the prompt fits | Preserves question and most relevant context | Requires additional logic |

