/**
 * Store departments, in navigation order. Mirrors `app/services/product/catalog.py`
 * (also served at GET /departments); kept here so the navigation renders without a
 * request.
 */

export const DEPARTMENTS = Object.freeze([
    { slug: 'women', label: 'Women', indexGroup: 'Ladieswear' },
    { slug: 'men', label: 'Men', indexGroup: 'Menswear' },
    { slug: 'teens', label: 'Teens', indexGroup: 'Divided' },
    { slug: 'kids', label: 'Kids', indexGroup: 'Baby/Children' },
    { slug: 'sport', label: 'Sport', indexGroup: 'Sport' },
]);

/** @param {string} slug */
export function departmentBySlug(slug) {
    return DEPARTMENTS.find((d) => d.slug === slug) || null;
}

/** @param {string} indexGroup e.g. `Menswear` (a product's `department`). */
export function departmentByIndexGroup(indexGroup) {
    return DEPARTMENTS.find((d) => d.indexGroup === indexGroup) || null;
}
