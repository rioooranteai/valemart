"""Build the text query sets from the catalogue (deterministic for a seed).

A query names a type and a colour ("white hoodie"). Only pairs with at least
``min_positives`` matching products are used, so a perfect top 10 is always possible.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from eval.catalogue import Item
from eval.vocab import (
    COLOUR_WORDS,
    INDONESIAN_COLOUR_WORDS,
    INDONESIAN_TYPE_WORDS,
    TYPE_WORDS,
    colour_matches,
    type_matches,
)


@dataclass(frozen=True)
class Query:
    """A text query and what a correct result must be.

    Attributes:
        text: The words searched, e.g. ``white hoodie`` or ``hoodie putih``.
        type_word: English type word it names (a key of ``TYPE_WORDS``).
        colour_word: English colour word it names.
        words: The query's own type and colour words (Indonesian for Indonesian queries).
    """

    text: str
    type_word: str
    colour_word: str
    words: tuple[str, str]


def positives(catalogue: Sequence[Item], type_word: str, colour_word: str) -> int:
    """Number of products with both the type and the colour."""
    return sum(type_matches(type_word, i.category) and colour_matches(colour_word, i.colour) for i in catalogue)


def english_queries(catalogue: Sequence[Item], n: int, seed: int, min_positives: int = 10) -> list[Query]:
    """``n`` random "<colour> <type>" queries with enough matching products."""
    pairs = [
        (t, c) for t in sorted(TYPE_WORDS) for c in COLOUR_WORDS
        if positives(catalogue, t, c) >= min_positives
    ]
    chosen = random.Random(seed).sample(pairs, min(n, len(pairs)))
    return [Query(f"{c} {t}", t, c, (t, c)) for t, c in chosen]


def indonesian_queries(english: Sequence[Query]) -> list[Query]:
    """The same queries in Indonesian, "<jenis> <warna>": same type, colour and answers.

    Translating the English sample, rather than drawing a separate one, makes the two
    languages directly comparable, query by query.
    """
    queries = []
    for q in english:
        id_type, id_colour = INDONESIAN_TYPE_WORDS[q.type_word], INDONESIAN_COLOUR_WORDS[q.colour_word]
        queries.append(Query(f"{id_type} {id_colour}", q.type_word, q.colour_word, (id_type, id_colour)))
    return queries
