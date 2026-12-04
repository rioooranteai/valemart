/**
 * Category facets: the product types present in a result list.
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
