"""The store's departments and how they map to the catalogue's index groups.

The March 2026 code returned a hard-coded list of 20 categories from the old mini dataset,
none of which exist in the H&M catalogue now indexed. Vale Mart navigates by department
instead; each department is one H&M ``index_group`` value in the stored metadata, so a
department filter is a single equality condition in the vector index.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Department:
    """One entry of the store navigation.

    Attributes:
        slug: URL-safe identifier used by the API and the web app (``women``).
        label: Text shown in the navigation (``Women``).
        index_group: The ``index_group`` metadata value it filters on (``Ladieswear``).
    """

    slug: str
    label: str
    index_group: str


# Order = order in the navigation bar. The five H&M index groups cover every article.
DEPARTMENTS: tuple[Department, ...] = (
    Department("women", "Women", "Ladieswear"),
    Department("men", "Men", "Menswear"),
    Department("teens", "Teens", "Divided"),
    Department("kids", "Kids", "Baby/Children"),
    Department("sport", "Sport", "Sport"),
)

_BY_SLUG = {department.slug: department for department in DEPARTMENTS}


def department_by_slug(slug: str) -> Department | None:
    """Return the department with this slug, or None.

    Args:
        slug: A department slug, case-insensitive.

    Returns:
        The department, or None when the slug is unknown.
    """
    return _BY_SLUG.get(slug.strip().lower())
