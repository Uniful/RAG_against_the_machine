en.subject.pdf      Project requirements
vllm-0.10.1.zip     The source code and documentation that your AI will search
datasets_public.zip Questions, reference answers and correct source locations for testing
moulinette.zip      The evaluation tool that measures your retrieval performance
README.md           Instructions for using the moulinette

build your own small AI assistant capable of answering technical questions 
about an entire software repository

### vLLM
The repository provided is vLLM, an open-source library used for running 
and serving large language models
the 42 download version is identical with the open-source in:
curl -fL \
https://github.com/vllm-project/vllm/archive/refs/tags/v0.10.1.zip \
-o /tmp/vllm-official.zip

-then compare them in terminal:
jana@jana-macmini ~/_42/4_2_rag
 % mkdir -p /tmp/vllm-comparison/{school,official}
jana@jana-macmini ~/_42/4_2_rag
 % unzip -q vllm-0.10.1.zip -d /tmp/vllm-comparison/school
jana@jana-macmini ~/_42/4_2_rag
 % unzip -q vllm-official.zip -d /tmp/vllm-comparison/official
jana@jana-macmini ~/_42/4_2_rag
 % diff -qr \
    /tmp/vllm-comparison/school/vllm-0.10.1 \
    /tmp/vllm-comparison/official/vllm-0.10.1


You are not training an AI model. You are building a system that supplies 
an existing AI model with relevant knowledge (from that repository)

What will you actually program?
There are four main stages:
Stage	        Your task
Indexing	    Read files, divide them into smaller pieces (chunks) and build a searchable index.
Retrieval	    Find and rank the most relevant chunks for a given question.
Augmentation	Prepare the retrieved information and insert it into the LLM prompt.
Generation	    Let the language model generate an answer based on that information.

vLLM repository DOCUMENTS
       │
       ▼
    Chunking
        │
        ▼
    Tokenization                 ✓
        │
        ▼
    Calculate token importance   ← NEXT: TF-IDF
        │
        ▼
  Searchable index
       │
       │ ◄──── User question
       ▼
    Retrieval
       │
       ▼
    Receive question
        │
        ▼
    Rank relevant chunks
        │
        ▼
    Return top K chunks
        │
        ▼
    Give context to Qwen
        │
        ▼
    Generate answer



What technologies to use and learn:

Pydantic, uv, JSON, Makefile, flake8 and mypy

Technology	Purpose	                                        Requirement
pathlib     File and dir manipulation
TF-IDF	    Statistical text search	                        One of these two
BM25	    Relevance scoring algorithm, retrieval          One of these two
ast         python source code chunking        	            Mandatory
re          markdown chunking, tokenization
Python Fire	Creating a CLI                  	            Mandatory
tqdm        Progress bars	                                Mandatory
collections Counters and dictionaries
math        Evaluation calculations
time        Performance measurements
logging     Application logging
Qwen3-0.6B	Local language model	                        Mandatory
Recall@k	Measuring search quality	                    Mandatory
Embeddings	Representing meaning through numerical vectors	Bonus
Hybrid retrieval	Combining keyword and semantic search	Bonus
HTTP API	Making your application accessible to other programs	Bonus

The main challenge is finding the right information.

Your moulinette will measure how successfully your search engine finds the correct sources.
Evaluation criterion	                Requirement
Documentation Recall@5	                ≥ 80%
Code Recall@5	                        50%
Maximum chunk size	                    2,000 characters
Indexing entire repository	            ≤ 5 minutes
Retrieving results for 200 questions	≤ 90 seconds
- Recall@5 measures the proportion of correct reference sources found among 
your first five search results.
- The moulinette evaluates retrieval automatically; 
its answer evaluation command is not yet implemented.

several important areas of AI engineering:
- Natural Language Processing (NLP)
- Information retrieval
- Data preprocessing
- Statistical algorithms
- LLM integration
- Performance measurement
- Search engine architecture
The bonus parts are particularly interesting because semantic embeddings,
hybrid retrieval and HTTP APIs are widely used in professional AI applications.

time to learn fundamentals, not mastering the algorithms
1. Chunking     How to divide documents intelligently       1-2 hours
2. TF-IDF       How to calculate the importance of words    2-3 hours
3. BM25         How to rank documents by relevance          2-3 hours
4. Recall@k     How to measure search quality               30-60 min
Then we can examine the datasets, design the architecture 
and divide the project into manageable modules, as we did with Pac-Man.

1. Chunking
Imagine you have a Python file containing 10,000 characters, but 
the language model needs only one particular function to answer a question.
You could split it every 2,000 characters, 
but you might cut a function in half and lose important context.
3 types:
fixed-size chunking, overlapping chunks, structure-based chunking 
and Python's ast module (Abstract Syntax Tree)

2. TF-IDF
Term Frequency – Inverse Document Frequency
Imagine three documents:
A: Python is a programming language.
B: Python supports object-oriented programming.
C: Pac-Man eats pellets.
If someone searches for Python programming,
how can your program mathematically determine which document is most relevant?
TF-IDF gives words numerical weights according to their frequency and rarity 
across documents.
Resources:
- YouTube – StatQuest TF-IDF
- Scikit-learn – TfidfVectorizer
I particularly recommend StatQuest for learning 
mathematical and statistical concepts visually.

3 — BM25
Best Matching 25
BM25 is another statistical search algorithm that 
addresses some limitations of TF-IDF.
For example, if the word Python appears 100 times in one document and 
10 times in another, does that necessarily make 
the first document ten times more relevant?
BM25 accounts for this problem and also considers document length.
Resources:
- YouTube – BM25 explained visually
- rank_bm25 Python library
You are required to implement either TF-IDF or BM25, not necessarily both. 
I would nevertheless learn both and eventually compare their performance.

4 — Recall@k
This is probably the easiest concept.
Suppose there are four correct sources for a question:
correct_sources = ["A", "B", "C", "D"]
Your search engine returns five results:
retrieved_sources = ["A", "X", "C", "Y", "B"]
You found three out of four correct sources.
Therefore:
Recall@5 = 3 / 4 = 75%
In your actual project, the moulinette also checks 
whether the retrieved character ranges 
sufficiently overlap the reference source ranges.

Lesson	Practical exercise
01	Split a Python file into meaningful chunks
02	Calculate TF-IDF manually with three sentences
03	Implement a small TF-IDF search engine
04	Understand the BM25 formula
05	Compare TF-IDF and BM25 results
06	Implement Recall@k
07	Experiment with the actual vLLM data
08	Design the project architecture

Step	What we will do
1	Explore the provided datasets
2	Explore the vLLM repository
3	Learn chunking using actual files, how to divide files properly
4	Learn tokenization and text preprocessing: How do computers process words
5	Understand TF-IDF with a small Python experiment: measure word importance
6	Understand BM25 and compare it with TF-IDF: rank relevant documents
7	Understand Recall@k and IoU (Intersection over Union): measure success
8   Indexing: make searching efficient
8   LLM integration: generate grounded answers
8	Design our project architecture: connect everything
9	Implement the project progressively
10	Test and optimise using the moulinette

vllm.zip
vLLM repository — our knowledge base, the archive contains 2,874 files: corpus
corpus — a collection of documents that we want to process, analyse or search.
.py, .json, .md, .cu, .sh, .cuh, .yaml 
We don't necessarily need to index every file. Deciding which files contain 
useful information will be one of our design decisions.

Datasets_public.zip
datasets_public/
└── public/
    ├── AnsweredQuestions/
    │   ├── dataset_code_public.json
    │   └── dataset_docs_public.json
    └── UnansweredQuestions/
        ├── dataset_code_public.json
        └── dataset_docs_public.json
code: 99 questions
documentation: 100 questions
The answered and unanswered datasets 
contain the same questions, but serve different purposes.
UnansweredQuestions — input to our program:
{
    "question_id": "17526382-7764-4120-b5e8-2d3726b8a4da",
    "question": "What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?"
}
AnsweredQuestions — reference for evaluation
{
    "question_id": "17526382-7764-4120-b5e8-2d3726b8a4da",
    "question": "What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?",
    "answer": "The `/v1/load_lora_adapter` endpoint is used to dynamically load a LoRA adapter in vLLM. You send a POST request to this endpoint with the adapter's name and path in the JSON payload.",
    "sources": [
        {
            "file_path": "data/raw/vllm-0.10.1/docs/features/lora.md",
            "first_character_index": 4695,
            "last_character_index": 6098
        }
    ]
}
ground truth — the reference information considered correct, 
against which we measure our application's performance

with open("docs/features/lora.md", "r") as f:
    text = f.read()
chunk = text[4695:6098]

For every chunk, we will need to remember something like:
class Chunk(BaseModel):    
    file_path: str    
    first_character_index: int    
    last_character_index: int    
    text: str



rag_against_the_machine/
│
├── src/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── models.py
│   ├── chunker.py
│   ├── tokenizer.py
│   ├── indexer.py
│   ├── retriever.py
│   ├── generator.py
│   └── evaluator.py
│
├── data/
│   ├── raw/
│   │   └── vllm-0.10.1/
│   │
│   ├── processed/
│   │   ├── bm25_index/
│   │   └── chunks.json
│   │
│   ├── datasets/
│   │   ├── AnsweredQuestions/
│   │   └── UnansweredQuestions/
│   │
│   └── output/
│       ├── search_results/
│       └── search_results_and_answer/
│
├── tests/
│
├── pyproject.toml
├── uv.lock
├── Makefile
├── README.md
├── TODO.md
└── .gitignore

uv run python -m src index --max_chunk_size 2000