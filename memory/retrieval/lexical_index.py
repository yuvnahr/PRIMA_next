"""Opt-in BM25 for a single eligible, immutable retrieval snapshot."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from heapq import nsmallest

TOKEN = re.compile(r"[^\W_]+(?:['._/-][^\W_]+)*", re.UNICODE)
STOPWORDS = frozenset("a an and are as at be by did do does for from how in is it of on or the to was were what when where which who with".split())


def _terms(text: str) -> list[str]:
    return [term for term in TOKEN.findall(text.casefold().replace("’", "'")) if term not in STOPWORDS]


class LexicalIndex:
    """Index raw text once per eligible population. Rebuild after any source change."""

    def __init__(self, documents: Mapping[str, str]) -> None:
        postings: dict[str, list[tuple[str, int]]] = defaultdict(list)
        lengths = {}
        for source_id, text in documents.items():
            counts = Counter(_terms(text))
            lengths[source_id] = counts.total()
            for term, count in counts.items():
                postings[term].append((source_id, count))
        self._postings = dict(postings)
        self._lengths = lengths
        self._avg_length = sum(lengths.values()) / max(1, len(lengths)) or 1.0

    def rank(self, query: str, limit: int) -> list[tuple[str, float]]:
        scores: dict[str, float] = defaultdict(float)
        for term in sorted(set(_terms(query))):
            matches = self._postings.get(term, ())
            idf = math.log1p((len(self._lengths) - len(matches) + 0.5) / (len(matches) + 0.5))
            for source_id, count in matches:
                length_ratio = self._lengths[source_id] / self._avg_length
                scores[source_id] += idf * 2.2 * count / (count + 1.2 * (0.25 + 0.75 * length_ratio))
        return nsmallest(limit, scores.items(), key=lambda row: (-row[1], row[0]))
