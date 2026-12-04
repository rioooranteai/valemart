"""Turn an ``articles.csv`` row into what is stored and embedded for one product.

The text template was reverse-engineered from the 29,683 records already in the indexes
and reproduces every stored ``metadata.text`` exactly (checked on 2026-12-04). Changing
it changes what new records look like next to old ones: rebuild both indexes if you do.

Example (product 0111586001)::

    Shape Up 30 den 1p Tights. Leggings/Tights for women in dark Black, solid.
    Socks and Tights. Tights with built-in support to lift the bottom. ...

That is: ``<name>. <type> for <audience> in <colour>, <pattern>. <garment group>.
<description>``, where

- the name loses a trailing variant counter (``Carolina sweater (1)``);
- the colour is the perceived value (lower case) + colour group, the value being dropped
  when the colour already starts with it (``Dark`` + ``Dark Blue`` -> ``Dark Blue``), plus
  the perceived master colour in brackets when the colour does not contain it
  (``Black (Grey)``);
- ``Unknown`` / ``undefined`` values, and the garment groups ``Unknown`` and
  ``Special Offers``, are left out;
- every part ends with one sentence mark (``.`` unless it already ends with ``.!?``).
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_VARIANT_SUFFIX = re.compile(r"\s*\(\d+\)$")
_SIZES = re.compile(r"Sizes (\d+-\d+)")
_UNKNOWN = {"", "unknown", "undefined"}
_SKIPPED_GARMENT_GROUPS = {"Unknown", "Special Offers"}
_WOMEN_INDEXES = {"Ladieswear", "Ladies Accessories", "Lingeries/Tights"}
_WOMEN_SECTIONS = {"H&M+": "women, plus size,", "Mama": "women, maternity,"}


@dataclass(frozen=True)
class Document:
    """One product, ready to index.

    Attributes:
        product_id: 10-digit article ID.
        metadata: Stored with both records (``kind`` and ``text`` are added per record).
        text: What the text encoder embeds and the reranker reads.
    """

    product_id: str
    metadata: dict[str, Any]
    text: str


def _known(value: str | None) -> str:
    value = (value or "").strip()
    return "" if value.lower() in _UNKNOWN else value


def product_name(row: dict[str, str]) -> str:
    """Product name without a trailing ``(n)`` variant counter."""
    return _VARIANT_SUFFIX.sub("", row["prod_name"]).strip()


def audience(row: dict[str, str]) -> str:
    """Who the product is for, from the H&M index and section names."""
    index, section = row["index_name"], row["section_name"]
    lowered = section.lower()
    if index in _WOMEN_INDEXES:
        return _WOMEN_SECTIONS.get(section, "women")
    if index == "Menswear":
        return "men"
    if index == "Divided":
        return "teens"
    if index == "Sport":
        who = "men" if lowered.startswith("men") else "kids" if "kid" in lowered else "women"
        return f"{who}, sportswear,"
    sizes = _SIZES.search(index)
    if sizes:
        if index.startswith("Baby"):
            who = "baby girls" if "girl" in lowered else "baby boys" if "boy" in lowered else "babies"
        else:
            who = "girls" if "girl" in lowered else "boys" if "boy" in lowered else "kids"
        return f"{who}, sizes {sizes.group(1)},"
    return "kids"


def colour_phrase(row: dict[str, str]) -> str:
    """``dark Black (Grey)``-style colour description; empty when the colour is unknown."""
    value = _known(row["perceived_colour_value_name"])
    colour = _known(row["colour_group_name"])
    master = _known(row["perceived_colour_master_name"])
    if not colour:
        return ""
    phrase = colour if not value or colour.lower().startswith(value.lower()) else f"{value.lower()} {colour}"
    if master and master.lower() not in colour.lower():
        phrase += f" ({master})"
    return phrase


def product_text(row: dict[str, str]) -> str:
    """The embedded text of a product (see the module docstring)."""
    look = ", ".join(p for p in (colour_phrase(row), _known(row["graphical_appearance_name"]).lower()) if p)
    summary = f"{row['product_type_name']} for {audience(row)}" + (f" in {look}" if look else "")
    garment = row["garment_group_name"] if row["garment_group_name"] not in _SKIPPED_GARMENT_GROUPS else ""
    parts = [p.strip() for p in (product_name(row), summary, garment, row["detail_desc"])]
    return " ".join(p if p[-1] in ".!?" else f"{p}." for p in parts if p)


def to_document(row: dict[str, str]) -> Document:
    """Build the document of one ``articles.csv`` row."""
    product_id = row["article_id"]
    metadata = {
        "product_id": product_id,
        "product_code": row["product_code"],
        "name": product_name(row),
        "category": row["product_type_name"],
        "product_group": row["product_group_name"],
        "index_group": row["index_group_name"],
        "colour": _known(row["colour_group_name"]),
        "description": row["detail_desc"].strip(),
        "filename": f"{product_id}.jpg",
    }
    return Document(product_id=product_id, metadata=metadata, text=product_text(row))


def load_documents(path: Path) -> list[Document]:
    """Read every product of ``articles.csv`` (IDs keep their leading zeros)."""
    with path.open(encoding="utf-8", newline="") as handle:
        return [to_document(row) for row in csv.DictReader(handle)]
