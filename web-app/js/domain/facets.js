/**
 * Category facets: narrow the current results by product type, without a new search.
 */

/**
 * Categories present in the results, most frequent first.
 * @param {import('./product.js').Product[]} products
 * @returns {{value: string, count: number}[]}
 */
export function categoryFacets(products) {
    const counts = new Map();
    for (const { category } of products) {
        if (category) counts.set(category, (counts.get(category) || 0) + 1);
    }
    return [...counts]
        .map(([value, count]) => ({ value, count }))
        .sort((a, b) => b.count - a.count || a.value.localeCompare(b.value));
}

/**
 * Keep products whose category is selected; an empty selection keeps everything.
 * @param {import('./product.js').Product[]} products
 * @param {Set<string>} selected
 */
export function filterByCategories(products, selected) {
    return selected.size === 0 ? products : products.filter((p) => selected.has(p.category));
}
