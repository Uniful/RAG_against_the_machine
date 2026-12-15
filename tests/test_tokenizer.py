"""Tests for identifier-aware tokenization."""

from src.tokenizer import tokenize


def test_empty_text() -> None:
    assert tokenize("") == []


def test_whitespace() -> None:
    assert tokenize(" \n\t ") == []


def test_natural_language() -> None:
    assert tokenize("Hello world!") == [
        "hello", "world"
    ]


def test_lowercase() -> None:
    assert tokenize("HELLO") == ["hello"]


def test_snake_case() -> None:
    assert tokenize("load_model") == [
        "load_model", "load", "model"
    ]


def test_camel_case() -> None:
    assert tokenize("loadModel") == [
        "loadmodel", "load", "model"
    ]


def test_pascal_case() -> None:
    assert tokenize("CacheManager") == [
        "cachemanager", "cache", "manager",
        "cachemanag", "cach", "manag",
    ]


def test_acronym() -> None:
    assert tokenize("HTTPServer") == [
        "httpserver", "http", "server"
    ]


def test_complex_identifier() -> None:
    assert tokenize("AsyncLLMEngine") == [
        "asyncllmengine", "async", "llm", "engine",
        "asyncllmengin", "engin",
    ]


def test_punctuation() -> None:
    assert tokenize("model.generate()") == [
        "model", "generate", "generat",
    ]


def test_numbers() -> None:
    assert tokenize("max_tokens=2048") == [
        "max_tokens", "max", "tokens", "2048",
        "token",
    ]


def test_term_frequency() -> None:
    assert tokenize("model model model") == [
        "model", "model", "model"
    ]


def test_mixed_identifier() -> None:
    assert tokenize("get_HTTPResponse") == [
        "get_httpresponse", "get", "http", "response",
        "respons",
    ]


def test_stopwords() -> None:
    assert tokenize("the model is in the cache") == [
        "model", "cache", "cach",
    ]


def test_only_stopwords() -> None:
    assert tokenize("the is a") == []


def test_stemming() -> None:
    assert tokenize("loading models") == [
        "loading", "models", "load", "model",
    ]


def test_unchanged_stem() -> None:
    assert tokenize("model") == ["model"]
