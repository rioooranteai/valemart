"""Build the standard test dataset v2 from the catalogue and ``taxonomy.py``.

Deterministic for the seed; the file records the seed, the catalogue size and hashes of
the taxonomy and of its own content, so a report can name exactly what it measured.

Contents:

- ``queries``: every (type, colour) pair with at least ``MIN_POSITIVES`` exactly matching
  products (part A), and every (type, colour, department) triple likewise (part B); each
  with an English and an Indonesian text, and for part A the word-ablation variants.
- ``words``: labels of every Indonesian word (similar to English, compound, ambiguous).
- ``photos``: products with their distortion settings, stored explicitly.
- ``recommendations``: products, disjoint from the photos.
- ``timing``: items pairing one query with one photo.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
from collections import Counter
from collections.abc import Sequence
from difflib import SequenceMatcher
from pathlib import Path

from eval.dataset import taxonomy as tx

VERSION = "v2"
SEED = 2026
MIN_POSITIVES = 10
# Timing was 1000 when v2 was built; the run measured the first 450 (Pinecone read limit), and
# v2 was cut to those 450 on 2026-12-05. With 450 the build yields exactly that list.
SIZES = {"photos": 1300, "recommendations": 1000, "timing": 450}
SIMILAR_TO_ENGLISH = 0.6
OUT = Path(__file__).with_name(f"{VERSION}.json")


def base_colour(colour_group: str) -> str:
    """``Dark Blue`` -> ``blue``: the colour word of a catalogue colour group."""
    return colour_group.lower().split()[-1]


def similarity(a: str, b: str) -> float:
    """Character similarity of two words (difflib ratio, 0 to 1)."""
    return round(SequenceMatcher(None, a.lower(), b.lower()).ratio(), 2)


def _queries(items: Sequence) -> list[dict]:
    pairs = Counter((i.category, base_colour(i.colour)) for i in items)
    triples = Counter((i.category, base_colour(i.colour), i.department) for i in items)
    by_category = Counter((tx.TYPES[i.category][2], base_colour(i.colour)) for i in items)
    by_category_dept = Counter((tx.TYPES[i.category][2], base_colour(i.colour), i.department) for i in items)
    queries = []
    for (ptype, colour), n in sorted(pairs.items()):
        if n < MIN_POSITIVES:
            continue
        en_type, id_type, category = tx.TYPES[ptype]
        en_colour, id_colour = tx.COLOURS[colour]
        queries.append({
            "part": "A", "type": ptype, "category": category, "colour": colour, "department": None,
            "positives": n, "positives_category": by_category[(category, colour)],
            "en": f"{en_colour} {en_type}", "id": f"{id_type} {id_colour}",
            "variants": {
                "id_type_en_colour": f"{id_type} {en_colour}",
                "en_type_id_colour": f"{en_type} {id_colour}",
                "en_words_id_order": f"{en_type} {en_colour}",
            },
            "words": {"en": [en_type, en_colour], "id": [id_type, id_colour]},
        })
    for (ptype, colour, dept), n in sorted(triples.items()):
        if n < MIN_POSITIVES or dept not in tx.DEPARTMENTS:
            continue
        en_type, id_type, category = tx.TYPES[ptype]
        en_colour, id_colour = tx.COLOURS[colour]
        en_dept, id_dept = tx.DEPARTMENTS[dept]
        queries.append({
            "part": "B", "type": ptype, "category": category, "colour": colour, "department": dept,
            "positives": n, "positives_category": by_category_dept[(category, colour, dept)],
            "en": f"{en_colour} {en_type} {en_dept}", "id": f"{id_type} {id_colour} {id_dept}",
            "variants": {},
            "words": {"en": [en_type, en_colour, en_dept], "id": [id_type, id_colour, id_dept]},
        })
    for number, q in enumerate(queries, 1):
        q["id_"] = f"q{number:04d}"
    return [{"qid": q.pop("id_"), **q} for q in queries]


def _words() -> list[dict]:
    rows = []
    for kind, mapping in (("type", {v[0]: v[1] for v in tx.TYPES.values()}),
                          ("colour", dict(tx.COLOURS.values())),
                          ("department", dict(tx.DEPARTMENTS.values()))):
        for en, idn in mapping.items():
            correction = tx.NOT_SIMILAR_TO_ENGLISH.get(idn)
            rows.append({
                "kind": kind, "en": en, "id": idn,
                "similarity_to_english": similarity(en, idn),
                # Computed, except the reviewed corrections in the taxonomy.
                "similar_to_english": similarity(en, idn) >= SIMILAR_TO_ENGLISH and correction is None,
                "similar_correction": correction,
                "compound": len(idn.replace("-", " ").split()) > 1 and idn != "abu-abu",
                "ambiguous": tx.AMBIGUOUS_WORDS.get(idn),
            })
    return rows


def _photo(item, seed: int) -> dict:
    from eval.distort import draw

    s = draw(random.Random(f"{seed}:{item.product_id}"))
    return {
        "product_id": item.product_id, "product_code": item.product_code, "type": item.category,
        "category": tx.TYPES[item.category][2],
        "crop_keep": [round(v, 4) for v in s.keep], "crop_offset": [round(v, 4) for v in s.offset],
        "rotate_degrees": round(s.angle, 3), "blur_px": round(s.blur, 3),
    }


def build(items: Sequence, catalogue_size: int, seed: int = SEED) -> dict:
    """The dataset as a dict (``items``: catalogue products whose type and colour are in the taxonomy)."""
    rng = random.Random(f"{seed}:{VERSION}")
    queries = _queries(items)
    shuffled = rng.sample(list(items), len(items))
    photos = shuffled[: SIZES["photos"]]
    recs = shuffled[SIZES["photos"] : SIZES["photos"] + SIZES["recommendations"]]
    qids = [q["qid"] for q in queries]
    order = rng.sample(qids, len(qids))
    n_timing = min(SIZES["timing"], len(photos))  # one distinct photo per timing item
    # Every query once, in random order; when more items than queries, extra ones drawn again.
    extra = [order[i % len(order)] for i in range(max(0, n_timing - len(order)))]
    timing_q = (order + rng.sample(extra, len(extra)))[:n_timing]
    data = {
        "version": VERSION,
        "created": dt.date.today().isoformat(),
        "seed": seed,
        "min_positives": MIN_POSITIVES,
        "catalogue_products": catalogue_size,
        "products_in_taxonomy": len(items),
        "taxonomy_sha256": hashlib.sha256(Path(tx.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "queries": queries,
        "words": _words(),
        "photos": [_photo(i, seed) for i in photos],
        "recommendations": [
            {"product_id": i.product_id, "product_code": i.product_code, "type": i.category,
             "category": tx.TYPES[i.category][2]} for i in recs
        ],
        "timing": [
            {"qid": q, "photo": photos[n].product_id} for n, q in enumerate(timing_q)
        ],
    }
    body = json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")
    data["content_sha256"] = hashlib.sha256(body).hexdigest()
    return data


def load(path: Path = OUT) -> dict:
    """Read a built dataset and check its content hash."""
    data = json.loads(path.read_text(encoding="utf-8"))
    expected = data.pop("content_sha256")
    actual = hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    if actual != expected:
        raise ValueError(f"{path.name} was changed after it was built (content hash mismatch).")
    data["content_sha256"] = expected
    return data


def main(argv: Sequence[str]) -> int:
    """Command line: ``build`` (refuses to overwrite) or ``summary``."""
    parser = argparse.ArgumentParser(prog="python -m eval.dataset")
    parser.add_argument("step", choices=("build", "summary"))
    args = parser.parse_args(argv)
    if args.step == "build":
        if OUT.exists():
            raise SystemExit(f"{OUT.name} exists; a frozen dataset is never rebuilt. Make a new version.")
        from app.core.config import app_config, infra
        from app.tools.factory import build_image_store
        from devtools.hm.dataset import ARTICLES_CSV
        from eval.catalogue import load_catalogue

        store = build_image_store(app_config, infra.image_dir)
        catalogue = load_catalogue(ARTICLES_CSV, lambda p: store.find(p) is not None)
        items = [i for i in catalogue if i.category in tx.TYPES and base_colour(i.colour) in tx.COLOURS]
        OUT.write_text(json.dumps(build(items, len(catalogue)), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(summary(load()))
    return 0


def summary(d: dict) -> str:
    """A short human-readable description of a dataset."""
    q = d["queries"]
    parts = Counter(x["part"] for x in q)
    depts = Counter(x["department"] for x in q if x["part"] == "B")
    w = d["words"]
    lines = [
        f"Dataset {d['version']} (created {d['created']}, seed {d['seed']}, content {d['content_sha256'][:12]})",
        f"Catalogue {d['catalogue_products']} products, {d['products_in_taxonomy']} in the taxonomy",
        f"Queries: {len(q)} (A type+colour {parts['A']}, B +department {parts['B']}: "
        + ", ".join(f"{tx.DEPARTMENTS[k][0].removeprefix('for ')} {v}" for k, v in depts.most_common()) + ")",
        f"  per query: English, Indonesian; part A also 3 ablation variants -> {len(q) * 2 + parts['A'] * 3} texts",
        f"  matching products per query (strict): median {sorted(x['positives'] for x in q)[len(q) // 2]}, "
        f"min {min(x['positives'] for x in q)}, max {max(x['positives'] for x in q)}",
        f"  types used {len({x['type'] for x in q})}, categories {len({x['category'] for x in q})}, "
        f"colours {len({x['colour'] for x in q})}",
        f"Indonesian words: {len(w)}; similar to English {sum(x['similar_to_english'] for x in w)}, "
        f"compound {sum(x['compound'] for x in w)}, ambiguous {sum(bool(x['ambiguous']) for x in w)}",
        f"Photos: {len(d['photos'])}, distinct designs {len({p['product_code'] for p in d['photos']})}, "
        f"categories {len({p['category'] for p in d['photos']})}",
        f"Recommendations: {len(d['recommendations'])} (no overlap with photos: "
        f"{not ({p['product_id'] for p in d['photos']} & {r['product_id'] for r in d['recommendations']})})",
        f"Timing: {len(d['timing'])} items, {len({t['qid'] for t in d['timing']})} distinct queries, "
        f"{len({t['photo'] for t in d['timing']})} distinct photos",
    ]
    return "\n".join(lines)
