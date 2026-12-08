## TF-IDF
Term Frequency – Inverse Document Frequency.  

it is essentially a mathematical way of answering two questions:  
- How frequently does a word appear in this document?  
- How rare is that word across all our documents?  
We will calculate TF-IDF manually using three tiny documents,  
then implement it in ordinary Python using dictionaries, Counter and math.log().  

## TF
A word appearing frequently in a document is probably important to that document.  

TF = Occurrences of the word / Total words in document

## DF
a number of documents containing a particular word
```bash
documents = [
    "model model engine",
    "model lora adapter",
    "model model model cache"
]
```
it doesn't matter how many times the word appears inside each document:  
model appears six times in total, but its DF is 3, because it appears in three documents:
| Word | Document 1 | Document 2 | Document 3 | DF |
|---|---|---|---|---:|
| model | ✓ | ✓ | ✓ | 3 |
| engine | ✓ | | | 1 |
| lora | | ✓ | | 1 |
| adapter | | ✓ | | 1 |
| cache | | | ✓ | 1 |

implementation in python:
```bash
from collections import Counter

df = Counter()

for document in documents:
    tokens = document.split()
    unique_tokens = set(tokens)

    df.update(unique_tokens)

print(df)
```
-- output
```bash
Counter({
    'model': 3,
    'engine': 1,
    'lora': 1,
    'adapter': 1,
    'cache': 1
})
```

## IDF
importance to rare words.  
A word appearing in very few documents is probably useful for distinguishing those documents from others.  

IDF = ln(N/DF)  

N - total number of documents  
DF - number of documents containing the word  
ln - natural logarithm (math.log()) in python  

Calculate IDF for model
There are three documents, and all three contain model.
IDF(model) = ln(3/3)
IDF(model) = ln(1) = 0

Calculate IDF for lora
Only one document contains lora.
IDF(lora) = \ln(3/1)
IDF(lora) \approx 1.099

The rare words receive a higher value!  
Why do we use a logarithm?  
A logarithm prevents the importance of extremely rare words from growing too dramatically.  


```bash
import math

idf = {}

N = len(documents)

for word, frequency in df.items():
    idf[word] = math.log(N / frequency)

print(idf)
```

## TF-IDF
multiply these two values, we obtain the importance of a word in a particular document.  

TF-IDF = TF * IDF

| Word | TF | IDF | TF-IDF |
|---|---:|---:|---:|
| model | 0.333 | 0.000 | 0.000 |
| lora | 0.333 | 1.099 | 0.366 |
| adapter | 0.333 | 1.099 | 0.366 |

## python TF-IDF search engine
educational implementation
```bash
import math
from collections import Counter


documents = [
    "model model engine",
    "model lora adapter",
    "model model model cache"
]

query = "model lora"

# 1. Tokenization
tokenized_docs = [doc.split() for doc in documents]

# 2. Document frequency
df = Counter()

for tokens in tokenized_docs:
    df.update(set(tokens))

# 3. Inverse document frequency
N = len(documents)

idf = {
    word: math.log(N / frequency)
    for word, frequency in df.items()
}

# 4. Calculate scores
query_tokens = set(query.split())

for tokens in tokenized_docs:

    counts = Counter(tokens)
    score = 0.0

    for word in query_tokens:

        tf = counts[word] / len(tokens)

        score += tf * idf.get(word, 0.0)

    print("Document:", " ".join(tokens))
    print("Score:", round(score, 3))
    print()
```
--  output
```
Document: model model engine
Score: 0.0

Document: model lora adapter
Score: 0.366

Document: model model model cache
Score: 0.0
```
Our search engine has found the correct document.  
Real TF-IDF search engines often use smoothed IDF formulas, vector normalization and cosine similarity.

## indexing time vs search time
```bash
INDEXING TIME (performed once)
│
├── Read files
├── Create chunks
├── Tokenize chunks
├── Calculate document frequencies
├── Calculate IDF values
└── Save searchable index


SEARCH TIME (for every question)
│
├── Tokenize question
├── Use previously calculated statistics
├── Calculate relevance scores
├── Rank chunks
└── Return top K chunks
```
We don't want to read thousands of files and recalculate all our document statistics every time somebody asks a question.  

This is one reason why our subject requires a persistent index.  

| Concept | Question it answers |
|---|---|
| TF | How frequently does this word appear in this chunk? |
| DF | How many chunks contain this word? |
| IDF | How rare is this word across all chunks? |
| TF-IDF | How informative is this word in this particular chunk? |

Frequent locally + rare globally = high importance.  