"""Rows and expected texts taken from articles.csv and the stored index records."""

import pytest

from devtools.indexing.documents import audience, colour_phrase, product_text, to_document


def row(**overrides):
    base = {
        "article_id": "0111586001", "product_code": "0111586", "prod_name": "Shape Up 30 den 1p Tights",
        "product_type_name": "Leggings/Tights", "product_group_name": "Garment Lower body",
        "graphical_appearance_name": "Solid", "colour_group_name": "Black",
        "perceived_colour_value_name": "Dark", "perceived_colour_master_name": "Black",
        "index_name": "Lingeries/Tights", "index_group_name": "Ladieswear",
        "section_name": "Womens Nightwear, Socks & Tigh", "garment_group_name": "Socks and Tights",
        "detail_desc": "Tights with built-in support to lift the bottom. Black in 30 denier and light amber in 15 denier.",
    }
    return {**base, **overrides}


def test_reproduces_a_stored_record():
    document = to_document(row())
    assert document.text == (
        "Shape Up 30 den 1p Tights. Leggings/Tights for women in dark Black, solid. Socks and Tights. "
        "Tights with built-in support to lift the bottom. Black in 30 denier and light amber in 15 denier."
    )
    assert document.metadata == {
        "product_id": "0111586001", "product_code": "0111586", "name": "Shape Up 30 den 1p Tights",
        "category": "Leggings/Tights", "product_group": "Garment Lower body", "index_group": "Ladieswear",
        "colour": "Black", "description": row()["detail_desc"], "filename": "0111586001.jpg",
    }


@pytest.mark.parametrize(
    ("value", "colour", "master", "expected"),
    [
        ("Dark", "Black", "Black", "dark Black"),
        ("Dark", "Dark Blue", "Blue", "Dark Blue"),
        ("Dusty Light", "Light Blue", "Blue", "dusty light Light Blue"),
        ("Dark", "Black", "Grey", "dark Black (Grey)"),
        ("Medium Dusty", "Greenish Khaki", "Khaki green", "medium dusty Greenish Khaki (Khaki green)"),
        ("Dark", "Black", "Unknown", "dark Black"),
        ("undefined", "Other", "undefined", "Other"),
        ("Dark", "Unknown", "Black", ""),
    ],
)
def test_colour_phrase(value, colour, master, expected):
    r = row(perceived_colour_value_name=value, colour_group_name=colour, perceived_colour_master_name=master)
    assert colour_phrase(r) == expected


@pytest.mark.parametrize(
    ("index", "section", "expected"),
    [
        ("Ladieswear", "Womens Everyday Collection", "women"),
        ("Ladieswear", "H&M+", "women, plus size,"),
        ("Ladieswear", "Mama", "women, maternity,"),
        ("Menswear", "Men Accessories", "men"),
        ("Divided", "Ladies Denim", "teens"),
        ("Sport", "Men H&M Sport", "men, sportswear,"),
        ("Sport", "Ladies H&M Sport", "women, sportswear,"),
        ("Sport", "Kids Sports", "kids, sportswear,"),
        ("Children Sizes 92-140", "Girls Underwear & Basics", "girls, sizes 92-140,"),
        ("Children Sizes 134-170", "Boys Underwear & Basics", "boys, sizes 134-170,"),
        ("Baby Sizes 50-98", "Baby Girl", "baby girls, sizes 50-98,"),
        ("Baby Sizes 50-98", "Baby Essentials & Complements", "babies, sizes 50-98,"),
        ("Children Accessories, Swimwear", "Kids & Baby Shoes", "kids"),
    ],
)
def test_audience(index, section, expected):
    assert audience(row(index_name=index, section_name=section)) == expected


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"prod_name": "Carolina sweater (1)"}, "Carolina sweater. "),
        ({"prod_name": "Shaping Skinny R.W."}, "Shaping Skinny R.W. Leggings"),
        ({"prod_name": "Mandarine Lang!"}, "Mandarine Lang! Leggings"),
        ({"garment_group_name": "Special Offers"}, "solid. Tights with"),
        ({"graphical_appearance_name": "Unknown"}, "in dark Black. Socks"),
        ({"colour_group_name": "Unknown", "graphical_appearance_name": "Unknown"}, "for women. Socks"),
        ({"detail_desc": "Jersey scrunchie"}, "Socks and Tights. Jersey scrunchie."),
    ],
)
def test_text_edge_cases(overrides, expected):
    assert expected in product_text(row(**overrides))
