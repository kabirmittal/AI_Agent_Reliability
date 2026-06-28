"""Tests for the dependency-free text utilities."""

import pytest

from agent_auditor.textutil import (
    cosine,
    extract_numbers,
    jaccard,
    ngram_overlap,
    tokenize,
)


def test_tokenize_drops_stopwords_and_lowercases():
    toks = tokenize("The Quick brown FOX")
    assert "the" not in toks
    assert "quick" in toks and "brown" in toks and "fox" in toks


def test_tokenize_keeps_stopwords_when_asked():
    toks = tokenize("the fox", drop_stopwords=False)
    assert "the" in toks


def test_tokenize_empty():
    assert tokenize("") == []
    assert tokenize(None) == []


def test_jaccard_identical_and_disjoint():
    assert jaccard(["a", "b"], ["a", "b"]) == 1.0
    assert jaccard(["a"], ["b"]) == 0.0
    assert jaccard([], []) == 1.0
    assert jaccard(["a"], []) == 0.0


def test_jaccard_partial():
    assert jaccard(["a", "b"], ["b", "c"]) == pytest.approx(1 / 3)


def test_cosine_bounds():
    assert cosine(["a", "b"], ["a", "b"]) == pytest.approx(1.0)
    assert cosine(["a"], ["b"]) == 0.0
    assert cosine([], ["a"]) == 0.0


def test_ngram_overlap_directional():
    # all bigrams of a appear in b
    a = "the cat sat"
    b = "the cat sat on the mat"
    assert ngram_overlap(a, b, n=2) == pytest.approx(1.0)
    # nothing in common
    assert ngram_overlap("alpha beta", "gamma delta", n=2) == 0.0


def test_ngram_overlap_short_text_falls_back():
    # single token "a" can't form a bigram → falls back to unigram containment
    assert ngram_overlap("hello", "hello world", n=2) == pytest.approx(1.0)


def test_extract_numbers_canonicalizes():
    nums = extract_numbers("Revenue was 1,200 and 1200.0 and 3.5")
    assert "1200" in nums
    assert "3.5" in nums


def test_extract_numbers_empty():
    assert extract_numbers("no digits here") == set()
    assert extract_numbers(None) == set()
