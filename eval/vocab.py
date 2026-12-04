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

# English -> Indonesian, for every English word above, so both languages search the same
# queries. The word a shopper in Indonesia would type; the ten type and ten colour words of
# the portfolio's chart are kept as they were. Some are the English word itself because
# Indonesian uses the loanword (hoodie, blazer, jumpsuit); that is the language, not a bias.
INDONESIAN_TYPE_WORDS: dict[str, str] = {
    "trousers": "celana panjang", "sweater": "sweter", "dress": "gaun", "t-shirt": "kaos",
    "blouse": "blus", "top": "atasan", "jacket": "jaket", "shorts": "celana pendek",
    "shirt": "kemeja", "skirt": "rok", "vest top": "singlet", "hoodie": "hoodie",
    "boots": "sepatu bot", "sneakers": "sepatu kets", "blazer": "blazer",
    "cardigan": "kardigan", "leggings": "legging", "bag": "tas", "bikini top": "atasan bikini",
    "sandals": "sandal", "beanie": "kupluk", "scarf": "syal", "coat": "mantel",
    "jumpsuit": "jumpsuit", "swimsuit": "baju renang", "polo shirt": "kaos polo", "cap": "topi",
}
INDONESIAN_COLOUR_WORDS: dict[str, str] = {
    "black": "hitam", "white": "putih", "grey": "abu-abu", "beige": "krem", "blue": "biru",
    "red": "merah", "pink": "merah muda", "green": "hijau", "yellow": "kuning",
    "orange": "oranye", "brown": "cokelat", "purple": "ungu", "turquoise": "toska",
}
assert set(INDONESIAN_TYPE_WORDS) == set(TYPE_WORDS)
assert set(INDONESIAN_COLOUR_WORDS) == set(COLOUR_WORDS)


def type_matches(type_word: str, category: str) -> bool:
    """Whether a product type is one the English type word names."""
    return category in TYPE_WORDS[type_word]


def colour_matches(colour_word: str, colour_group: str) -> bool:
    """Whether a colour group contains the English colour word as a whole word."""
    return colour_word in colour_group.lower().split()
