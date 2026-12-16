# tokenizer.py

"""
Identifier-aware tokenization for lexical retrieval.
e.g.
Hello world!    ->	hello, world
load_model	    -> load_model, load, model
CacheManager	-> cachemanager, cache, manager
AsyncLLMEngine	-> asyncllmengine, async, llm, engine

Normalize natural language and programming identifiers using
lowercasing, identifier expansion, stopword filtering, and
English stemming.
Preserve repeated tokens for BM25 term frequency scoring.
"""

import re
import Stemmer

STEMMER: Stemmer.Stemmer = Stemmer.Stemmer("english")

STOPWORDS: set[str] = {
    "a", "an", "the", "is", "are", "was", "were",
    "be", "been", "being", "of", "to", "in", "on",
    "at", "by", "for", "with", "and", "or",
    "what", "which", "how", "where", "when",
    "does", "do", "did", "it", "its", "this",
    "that", "these", "those", "you", "your",
}


def tokenize(text: str) -> list[str]:
    """Extract normalized words and identifier components.

    Preserve lowercase original identifiers and expand snake_case,
    camelCase, PascalCase, and acronym-based identifiers.
    Remove common English stopwords and append distinct stems
    for alphabetic tokens. Preserve repeated tokens for BM25
    term frequency scoring.

    Args:
        text: Source document or search query to tokenize.

    Returns:
        List of normalized tokens, identifier components,
        and additional stemmed tokens.
    """
    tokens: list[str] = []
    # finds all non-overlapping matches throughout the string
    # preserve underscores, they are part of Python identifiers
    words: list[str] = re.findall(r"[a-zA-Z0-9_]+", text)

    for word in words:
        original: str = word.lower()  # preserve the original word
        tokens.append(original)  # AsyncLLMEngine -> asyncllmengine

        # Split snake_case identifiers.
        expanded: str = word.replace("_", " ")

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
        parts: list[str] = expanded.lower().split()

        # "load_model" -> ["load_model", "load", "model"]
        for part in parts:
            if part != original:  # if original was changed
                tokens.append(part)
        # not removing all duplicates using set()
        # cos bm25 is sensitive to term frequency
    filtered_tokens: list[str] = [
        token for token in tokens
        if token not in STOPWORDS
    ]

    stemmed_tokens: list[str] = []

    for token in filtered_tokens:
        if token.isalpha():
            stem: str = STEMMER.stemWord(token)
            if stem != token:
                stemmed_tokens.append(stem)

    return filtered_tokens + stemmed_tokens
