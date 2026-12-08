# Tokenization

to find the chunk that is most relevant to a question
tokenization is the first step towards building our search engine  

What is tokenization:
text division into smaller units called "tokens".
token = word or part of a programming identifier

```bash
text = "Pac-Man eats pellets and ghosts chase Pac-Man."
```
### Normalization
that Pac-Man, pac-man, Pac-Man. are the same meaning
lowercase conversion
```bash
text = "Pac-Man eats pellets. Ghosts chase Pac-Man!"
tokens = re.findall(r"[a-z0-9]+", text.lower())  # only numbers and letter, lowercase
print(tokens)
```
--
output:
```bash
['pac', 'man', 'eats', 'pellets', 'ghosts',
 'chase', 'pac', 'man']
```

simple tokenizer:
```bash
import re
def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())
```

-----------------------
### regex refresh 
| Expression | Meaning |
|---|---|
| `r"..."` | Raw Python string |
| `[a-z]` | Any lowercase letter from a to z |
| `([A-Z])` | Capture an uppercase letter |
| `[0-9]` | Any digit |
| `[a-z0-9]` | Any lowercase letter or digit |
| `+` | One or more consecutive occurrences |
| `re.findall()` | Return all matching strings |
| `re.sub('a', 'x', string)` | Return string with a replaced by x in string
| `\1` | Content of the first captured group |
| `\2` | Content of the second captured group |
| `r"\1 \2"` | Insert a space between the two groups |

-------------------------
 
### the 1st search engine
Lexical retrieval searches for matching words or tokens between a question and documents.
TF-IDF and BM25, which we will learn next, are more sophisticated versions of this general principle.

```bash
import re


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


chunks = [
    "Pac-Man eats pellets to increase his score.",
    "Ghosts chase the player through the maze.",
    "The player moves using the arrow keys."
]

query = "How does the player move using arrow keys?"

query_tokens = set(tokenize(query))

for chunk in chunks:
    chunk_tokens = set(tokenize(chunk))

    common = query_tokens & chunk_tokens

    score = len(common)

    print("Chunk:", chunk)
    print("Common tokens:", sorted(common))
    print("Score:", score)
    print()
```
--
output
```bash
Chunk: Pac-Man eats pellets to increase his score.
Common tokens: []
Score: 0

Chunk: Ghosts chase the player through the maze.
Common tokens: ['player', 'the']
Score: 2

Chunk: The player moves using the arrow keys.
Common tokens: ['arrow', 'keys', 'player', 'the', 'using']
Score: 5
```

Our search engine has successfully identified the most relevant chunk!
| Chunk | Score | Rank |
|---|---:|---:|
| The player moves using the arrow keys. | 5 | 1 |
| Ghosts chase the player through the maze. | 2 | 2 |
| Pac-Man eats pellets to increase his score. | 0 | 3 |



## An improved tokenizer for our project
using regex re.sub that replaces the original text with substring accoring regex description.

Keeping both complete identifiers and their components is my proposed strategy, not an explicit requirement of the quoted paragraph. We will need to test whether it improves Recall@5 on our actual datasets.
```bash
import re

def tokenize(text: str) -> list[str]:
    tokens = []

    words = re.findall(r"[a-zA-Z0-9_]+", text)

    for word in words:

        # Preserve the original identifier (normalized)
        tokens.append(word.lower())         # we keep also load_lora_adapter

        # Split snake_case                  # and also load lora adapter 
        parts = word.replace("_", " ")      # to match a complete identifier

        # Split acronyms followed by words  # LLMEngine -> LLM Engine
        parts = re.sub(
            r"([A-Z]+)([A-Z][a-z])",        # this wil be replaced
            r"\1 \2",                       # by this
            parts                           # in the original string variable parts
        )

        # Split CamelCase                   # CacheManater -> Cache Manager
        parts = re.sub(
            r"([a-z0-9])([A-Z])",
            r"\1 \2",
            parts
        )

        # Extract individual components
        for part in parts.lower().split():
            if part != word.lower():
                tokens.append(part)

    return tokens
```

```bash
print(tokenize("load_lora_adapter"))
print(tokenize("CacheManager"))
print(tokenize("AsyncLLMEngine"))
print(tokenize("model"))
```
--  
output
```bash
['load_lora_adapter', 'load', 'lora', 'adapter']
['cachemanager', 'cache', 'manager']
['asyncllmengine', 'async', 'llm', 'engine']
['model']
```

### Stop words

some words carry much more useful information than others.
how -> low
does -> low
the -> low
player -> high
move -> high,...
Common words such as the, a, is, of and and are often called stop words.
We could remove them:
```bash
STOP_WORDS = {
    "the", "a", "an", "is", "are",
    "of", "and", "to", "in", "how", "does"
}
tokens = tokenize("How does the player move using arrow keys?")

tokens = [
    token for token in tokens
    if token not in STOP_WORDS
]

print(tokens)
```
-- output
```bash
['player', 'move', 'using', 'arrow', 'keys']
```
For our project, we do not remove stop words initially.
Because TF-IDF and BM25 already have mechanisms for giving less importance to very common words. Also, some ordinary English words have important meanings in programming.

Why simple word matching is not enough
```bash
documents = [
    "The model is loaded into the engine.",
    "The model supports LoRA adapters.",
    "The model uses the model configuration."
]
query = "Which model supports LoRA?"
```
Should the word model have the same importance as the word LoRA?  
Probably not.
The word model appears everywhere, so it is not very useful for distinguishing documents.  
The word lora appears in only one document, so it is extremely useful for identifying the relevant document.  
Rare words are often more informative than common words.  
This observation is the fundamental idea behind TF-IDF.  

### two different kinds of tokenization in RAG

| | Search engine tokenization | LLM tokenization |
|---|---|---|
| Purpose | Find relevant documents | Process language inside the model |
| Used by | TF-IDF, BM25 | Qwen, GPT, etc. |
| Tokens | Words, identifiers, word parts | Model-specific subwords |
| Who defines it? | We do | Model developers |
| Implementation | Our Python function | Pretrained model tokenizer |