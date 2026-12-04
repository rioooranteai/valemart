"""Query words and categories of the standard test dataset (v2).

Every catalogue product type a shopper would type, with the word used in an English and an
Indonesian query, and the category used by the lenient ("as a shopper sees it") score. The
strict score needs the exact product type. Fixed before any result was seen (reviewed
2026-12-04); a change after results means a new dataset version.

Rule for a category: only types a shopper would accept as an answer to the same word.
"""

from __future__ import annotations

# catalogue product type: (English query word, Indonesian query word, category)
TYPES: dict[str, tuple[str, str, str]] = {
    # bottoms
    "Trousers": ("trousers", "celana panjang", "trousers"),
    "Outdoor trousers": ("outdoor trousers", "celana outdoor", "trousers"),
    "Leggings/Tights": ("leggings", "legging", "leggings"),
    "Shorts": ("shorts", "celana pendek", "shorts"),
    "Skirt": ("skirt", "rok", "skirt"),
    # one-piece
    "Dress": ("dress", "gaun", "dress"),
    "Jumpsuit/Playsuit": ("jumpsuit", "jumpsuit", "jumpsuit"),
    "Dungarees": ("dungarees", "overall", "jumpsuit"),
    # tops
    "T-shirt": ("t-shirt", "kaos", "t-shirt"),
    "Polo shirt": ("polo shirt", "kaos polo", "t-shirt"),
    "Top": ("top", "atasan", "top"),
    "Vest top": ("tank top", "tank top", "top"),
    "Bodysuit": ("bodysuit", "bodysuit", "top"),
    "Shirt": ("shirt", "kemeja", "shirt"),
    "Blouse": ("blouse", "blus", "shirt"),
    # knitwear and sweats
    "Sweater": ("sweater", "sweter", "sweater"),
    "Hoodie": ("hoodie", "hoodie", "sweater"),
    "Cardigan": ("cardigan", "kardigan", "cardigan"),
    # outerwear
    "Jacket": ("jacket", "jaket", "outerwear"),
    "Coat": ("coat", "mantel", "outerwear"),
    "Outdoor Waistcoat": ("puffer vest", "rompi", "outerwear"),
    "Blazer": ("blazer", "blazer", "blazer"),
    # swimwear
    "Swimsuit": ("swimsuit", "baju renang", "swimwear"),
    "Bikini top": ("bikini top", "atasan bikini", "swimwear"),
    "Swimwear bottom": ("bikini bottoms", "celana bikini", "swimwear"),
    "Swimwear set": ("bikini set", "set bikini", "swimwear"),
    "Sarong": ("sarong", "sarung pantai", "swimwear"),
    # nightwear
    "Pyjama set": ("pyjamas", "piyama", "nightwear"),
    "Pyjama bottom": ("pyjama bottoms", "celana piyama", "nightwear"),
    "Pyjama jumpsuit/playsuit": ("pyjama jumpsuit", "piyama terusan", "nightwear"),
    "Night gown": ("nightgown", "gaun tidur", "nightwear"),
    # footwear
    "Sandals": ("sandals", "sandal", "sandals"),
    "Heeled sandals": ("heeled sandals", "sandal hak", "sandals"),
    "Flip flop": ("flip flops", "sandal jepit", "sandals"),
    "Slippers": ("slippers", "sandal rumah", "sandals"),
    "Wedge": ("wedges", "sepatu wedges", "shoes"),
    "Sneakers": ("sneakers", "sepatu kets", "shoes"),
    "Pumps": ("heels", "sepatu hak tinggi", "shoes"),
    "Ballerinas": ("ballet flats", "sepatu balet", "shoes"),
    "Flat shoe": ("flat shoes", "sepatu flat", "shoes"),
    "Boots": ("boots", "sepatu bot", "boots"),
    # headwear and hair
    "Hat/beanie": ("beanie", "kupluk", "hat"),
    "Hat/brim": ("hat", "topi lebar", "hat"),
    "Cap/peaked": ("cap", "topi", "hat"),
    "Hair/alice band": ("headband", "bando", "hair accessory"),
    "Hair clip": ("hair clip", "jepit rambut", "hair accessory"),
    "Hair string": ("hair tie", "ikat rambut", "hair accessory"),
    # jewellery: different uses, not grouped
    "Earring": ("earrings", "anting", "earrings"),
    "Necklace": ("necklace", "kalung", "necklace"),
    "Bracelet": ("bracelet", "gelang", "bracelet"),
    "Ring": ("ring", "cincin", "ring"),
    # other accessories: not grouped
    "Bag": ("bag", "tas", "bag"),
    "Wallet": ("wallet", "dompet", "wallet"),
    "Scarf": ("scarf", "syal", "scarf"),
    "Gloves": ("gloves", "sarung tangan", "gloves"),
    "Belt": ("belt", "ikat pinggang", "belt"),
    "Tie": ("tie", "dasi", "tie"),
    # "kacamata hitam" would clash with the colour word "hitam" (black).
    "Sunglasses": ("sunglasses", "kacamata gelap", "sunglasses"),
}

# Catalogue buckets, not words a shopper types.
EXCLUDED_TYPES = ("Other accessories", "Other shoe", "Garment Set")

# Base colour word (last word of the catalogue colour group) -> (English, Indonesian).
COLOURS: dict[str, tuple[str, str]] = {
    "black": ("black", "hitam"), "white": ("white", "putih"), "grey": ("grey", "abu-abu"),
    "beige": ("beige", "krem"), "blue": ("blue", "biru"), "red": ("red", "merah"),
    "pink": ("pink", "merah muda"), "green": ("green", "hijau"), "yellow": ("yellow", "kuning"),
    "orange": ("orange", "oranye"), "brown": ("brown", "cokelat"), "purple": ("purple", "ungu"),
    "turquoise": ("turquoise", "toska"), "khaki": ("khaki", "khaki"),
    "gold": ("gold", "emas"), "silver": ("silver", "perak"),
}
EXCLUDED_COLOURS = ("other", "unknown", "transparent", "bronze/copper")

# The store's five departments (app/services/product/catalog.py), keyed by the index group
# they filter on -> (English phrase, Indonesian phrase).
DEPARTMENTS: dict[str, tuple[str, str]] = {
    "Ladieswear": ("for women", "wanita"),
    "Menswear": ("for men", "pria"),
    "Divided": ("for teens", "remaja"),
    "Baby/Children": ("for kids", "anak"),
    "Sport": ("for sport", "olahraga"),
}


# Indonesian words that are hard for a reason other than the language itself, labelled
# before any result (test plan E4). "Compound" words have more than one part; the
# "similar to English" label is computed, not judged (see eval.dataset.build).
AMBIGUOUS_WORDS: dict[str, str] = {
    "cokelat": "also means chocolate",
    "merah muda": "contains merah (red)",
    "kaos": "kaos kaki means socks",
    "atasan": "also means superior, boss",
    "emas": "also the metal gold",
    "perak": "also the metal silver",
    "krem": "also cream (food, cosmetics)",
    "tas": "also a generic word for any bag or case",
    "anak": "means child, also used for young animals",
}

# Manual corrections of the computed "similar to English" label, where the letters match by
# chance and the words are not related (reviewed 2026-12-04, before any run).
NOT_SIMILAR_TO_ENGLISH: dict[str, str] = {
    "bando": "headband: shared letters only",
    "sepatu kets": "sneakers: shared letters only",
}
