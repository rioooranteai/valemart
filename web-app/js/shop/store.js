/**
 * The shop page state, and the only way to change it.
 *
 * Modules read with `get()`, change with `set(patch)` and redraw in `subscribe()`;
 * none of them touches another module's DOM.
 */

import { DEFAULT_IMAGE_WEIGHT } from '../config.js';

/**
 * @typedef {object} ShopState
 * @property {File|null} image          Photo in the search bar.
 * @property {string} query             Words in the search bar.
 * @property {{image: File|null, query: string}|null} submitted  What the grid was searched
 *     with; null shows "New in".
 * @property {number} imageWeight       Photo weight in a photo + words search, 0..1.
 * @property {boolean} rerank           Rerank the words' candidates (photo + words).
 * @property {string} department        Department slug, '' for all.
 * @property {string} category          Product type, '' for all.
 * @property {{value: string, count: number}[]} facets  Categories offered in the filter.
 * @property {import('../domain/product.js').Product[]|null} results  null while loading first.
 * @property {{kind: 'new-in'|'search', mode?: string, query?: string, reranked?: boolean,
 *     rerankRequested?: boolean}|null} view  What `results` are.
 * @property {string} sort              Sort key (domain/sorting.js).
 * @property {number} columns           Grid columns (4, 8 or 10).
 * @property {boolean} loading
 */

/** @returns {ShopState} */
export function initialState() {
    return {
        image: null,
        query: '',
        submitted: null,
        imageWeight: DEFAULT_IMAGE_WEIGHT,
        rerank: true,
        department: '',
        category: '',
        facets: [],
        results: null,
        view: null,
        sort: 'relevance',
        columns: 8,
        loading: false,
    };
}

/**
 * @template T
 * @param {T} initial
 */
export function createStore(initial) {
    let state = initial;
    const listeners = new Set();
    return {
        /** @returns {T} */
        get: () => state,
        /** @param {Partial<T>} patch */
        set(patch) {
            state = { ...state, ...patch };
            listeners.forEach((listener) => listener(state));
        },
        /** @param {(state: T) => void} listener @returns {() => void} unsubscribe */
        subscribe(listener) {
            listeners.add(listener);
            return () => listeners.delete(listener);
        },
    };
}

/**
 * Which search a photo and words describe.
 * @param {{image: File|null, query: string}|null} input
 * @returns {'hybrid'|'image'|'text'|null} null: nothing to search ("New in").
 */
export function searchMode(input) {
    if (!input) return null;
    const hasText = input.query.trim() !== '';
    if (input.image && hasText) return 'hybrid';
    if (input.image) return 'image';
    return hasText ? 'text' : null;
}
