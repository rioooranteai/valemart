/**
 * Result ordering. Pure functions: they return a new array and never mutate the input.
 */

/** Sort keys offered by the results header, in display order. */
export const SORT_OPTIONS = Object.freeze([
    { key: 'relevance', label: 'Best match' },
    { key: 'price-asc', label: 'Price: low to high' },
    { key: 'price-desc', label: 'Price: high to low' },
    { key: 'name', label: 'Name: A to Z' },
]);

const COMPARATORS = {
    // The API already returns results best first; keep that order.
    relevance: null,
    'price-asc': (a, b) => a.price - b.price,
    'price-desc': (a, b) => b.price - a.price,
    name: (a, b) => a.name.localeCompare(b.name),
};

/**
 * @param {import('./product.js').Product[]} products In relevance order.
 * @param {string} key One of `SORT_OPTIONS`; unknown keys keep relevance order.
 */
export function sortProducts(products, key) {
    const compare = COMPARATORS[key];
    // Array.prototype.sort is stable, so ties keep their relevance order.
    return compare ? [...products].sort(compare) : [...products];
}
