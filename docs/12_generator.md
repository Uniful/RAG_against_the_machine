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