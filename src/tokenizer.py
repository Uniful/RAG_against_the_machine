# tokenizer.py

"""
Identifier-aware tokenization for lexical retrieval.
e.g.
Hello world!    ->	hello, world
load_model	    -> load_model, load, model
CacheManager	-> cachemanager, cache, manager
AsyncLLMEngine	-> asyncllmengine, async, llm, engine

Limitation -> Possible improvement
English words only (ASCII letters) -> Unicode-aware tokenization |
`LoRAAdapter` splits imperfectly -> Special handling of technical acronyms |
`loading` and `load` are different tokens -> Stemming
Common words such as `the`, `is`, `a` -> Stopword filtering
Synonyms such as `remove` and `delete` -> Semantic retrieval
Identifier expansion increases document token count ->
        -> Evaluate its impact on BM25 length normalization


"""

import re
import Stemmer

STEMMER = Stemmer.Stemmer("english")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "be", "been", "being", "of", "to", "in", "on",
    "at", "by", "for", "with", "and", "or",
    "what", "which", "how", "where", "when",
    "does", "do", "did", "it", "its", "this",
    "that", "these", "those", "you", "your",
}


def tokenize(text: str) -> list[str]:
    """Extract normalized words and identifier components."""
    tokens: list[str] = []
    # finds all non-overlapping matches throughout the string
    # preserve underscores, they are part of Python identifiers
    words = re.findall(r"[a-zA-Z0-9_]+", text)

    for word in words:
        original = word.lower()  # preserve the original word
        tokens.append(original)  # AsyncLLMEngine -> asyncllmengine

        # Split snake_case identifiers.
        expanded = word.replace("_", " ")

        # Split acronyms followed by capitalized words.
        expanded = re.sub(
            r"([A-Z]+)([A-Z][a-z])",  # HTTPServer -> HTTP Server
            r"\1 \2",                 # AsyncLLMEngine -> AsyncLLM Engine
            expanded,
        )

        # Split camelCase and PascalCase identifiers.
        # CacheManager -> eM -> e M -> Cache Manager
        # AsyncLLM Engine -> cL -> c L -> Async LLM Engine
        expanded = re.sub(
            r"([a-z0-9])([A-Z])",
            r"\1 \2",
            expanded,
        )

        # Normalize and extract individual components.
        # "Async LLM Engine" -> ["async", "llm", "engine"]
        parts = expanded.lower().split()

        # "load_model" -> ["load_model", "load", "model"]
        for part in parts:
            if part != original:  # if original was changed
                tokens.append(part)
        # not removing all duplicates using set()
        # cos bm25 is sensitive to term frequency
    filtered_tokens = [
        token for token in tokens
        if token not in STOPWORDS
    ]

    stemmed_tokens: list[str] = []

    for token in filtered_tokens:
        if token.isalpha():
            stem = STEMMER.stemWord(token)
            if stem != token:
                stemmed_tokens.append(stem)

    return filtered_tokens + stemmed_tokens
