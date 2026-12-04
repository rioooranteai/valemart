"""Query words and how a result is judged to match them.

A type word matches a product whose H&M ``product_type_name`` is in its set. A colour word
matches a product whose ``colour_group_name`` contains the word as a whole word: "blue"
matches Blue, Light Blue, Dark Blue and Other Blue; "white" matches White and Off White;
"green" does not match Greenish Khaki. The rule is mechanical on purpose, so the labels
need no human judgement.
"""

from __future__ import annotations

# English type word -> product types it names.
TYPE_WORDS: dict[str, frozenset[str]] = {
    word: frozenset(types)
    for word, types in {
        "trousers": {"Trousers"}, "sweater": {"Sweater"}, "dress": {"Dress"},
        "t-shirt": {"T-shirt"}, "blouse": {"Blouse"}, "top": {"Top"}, "jacket": {"Jacket"},
        "shorts": {"Shorts"}, "shirt": {"Shirt"}, "skirt": {"Skirt"}, "vest top": {"Vest top"},
        "hoodie": {"Hoodie"}, "boots": {"Boots"}, "sneakers": {"Sneakers"}, "blazer": {"Blazer"},
        "cardigan": {"Cardigan"}, "leggings": {"Leggings/Tights"}, "bag": {"Bag"},
        "bikini top": {"Bikini top"}, "sandals": {"Sandals"}, "beanie": {"Hat/beanie"},
        "scarf": {"Scarf"}, "coat": {"Coat"}, "jumpsuit": {"Jumpsuit/Playsuit"},
        "swimsuit": {"Swimsuit"}, "polo shirt": {"Polo shirt"}, "cap": {"Cap/peaked"},
    }.items()
}

COLOUR_WORDS: tuple[str, ...] = (
    "black", "white", "grey", "beige", "blue", "red", "pink", "green", "yellow", "orange",
    "brown", "purple", "turquoise",
)

# Indonesian -> English, as listed in the portfolio's word-by-word chart.
INDONESIAN_TYPES: dict[str, str] = {
    "sweter": "sweater", "blazer": "blazer", "hoodie": "hoodie", "jaket": "jacket",
    "gaun": "dress", "rok": "skirt", "kaos": "t-shirt", "kemeja": "shirt",
    "kupluk": "beanie", "topi": "cap",
}
INDONESIAN_COLOURS: dict[str, str] = {
    "putih": "white", "hitam": "black", "merah": "red", "biru": "blue", "hijau": "green",
    "krem": "beige", "abu-abu": "grey", "merah muda": "pink", "kuning": "yellow",
    "cokelat": "brown",
}


def type_matches(type_word: str, category: str) -> bool:
    """Whether a product type is one the English type word names."""
    return category in TYPE_WORDS[type_word]


def colour_matches(colour_word: str, colour_group: str) -> bool:
    """Whether a colour group contains the English colour word as a whole word."""
    return colour_word in colour_group.lower().split()
