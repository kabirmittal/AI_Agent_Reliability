"""Dependency-free text utilities.

Detectors need cheap, deterministic similarity and overlap measures. We avoid
heavyweight NLP stacks on purpose: the engine must run in CI and in a tiny
sidecar container without pulling in torch. Everything here is pure-Python and
O(n) in token count.

If you want embedding-grade semantics, wire an LLM/embedding callable through
``DetectorContext`` — these functions are the always-available floor.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

__all__ = [
    "tokenize",
    "jaccard",
    "cosine",
    "ngram_overlap",
    "extract_numbers",
    "STOPWORDS",
]

# A compact English stopword set. Intentionally small — we only want to strip
# the highest-frequency function words so content words dominate similarity.
STOPWORDS: frozenset[str] = frozenset(
    """
    a an and are as at be by for from has have i in is it its of on or that the
    to was were will with this these those then than so if but not no yes you your
    we our they their he she his her them us me my mine ours do does did doing done
    can could should would may might must shall about into over under again further
    """.split()
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


def tokenize(text: str | None, *, drop_stopwords: bool = True) -> list[str]:
    """Lowercase word tokens. Optionally strips stopwords."""
    if not text:
        return []
    toks = [t.lower() for t in _TOKEN_RE.findall(text)]
    if drop_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    """Jaccard similarity of two token iterables in [0, 1]."""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


def cosine(a: Iterable[str], b: Iterable[str]) -> float:
    """Term-frequency cosine similarity in [0, 1]."""
    ca, cb = Counter(a), Counter(b)
    if not ca or not cb:
        return 0.0
    common = set(ca) & set(cb)
    dot = sum(ca[t] * cb[t] for t in common)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def ngram_overlap(text_a: str, text_b: str, n: int = 2) -> float:
    """Fraction of ``text_a`` n-grams that also occur in ``text_b``.

    Asymmetric on purpose: used to ask "how much of the claim is supported by
    the context", which is a directional question.
    """
    ta = tokenize(text_a, drop_stopwords=False)
    tb = tokenize(text_b, drop_stopwords=False)
    if len(ta) < n:
        # fall back to unigram containment for very short claims
        n = 1
    grams_a = list(zip(*[ta[i:] for i in range(n)])) if len(ta) >= n else []
    grams_b = set(zip(*[tb[i:] for i in range(n)])) if len(tb) >= n else set()
    if not grams_a:
        return 0.0
    hits = sum(1 for g in grams_a if g in grams_b)
    return hits / len(grams_a)


def extract_numbers(text: str | None) -> set[str]:
    """Normalized numeric tokens in text (e.g. for grounding numeric claims).

    Returns a set of canonical number strings ("1,200" and "1200" collapse).
    """
    if not text:
        return set()
    out: set[str] = set()
    for m in _NUM_RE.findall(text):
        cleaned = m.replace(",", "")
        try:
            f = float(cleaned)
        except ValueError:
            continue
        # canonicalize: drop trailing .0 so "12" == "12.0"
        out.add(str(int(f)) if f.is_integer() else str(f))
    return out
