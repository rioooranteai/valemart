/**
 * The shop page state, and the only way to change it.
 *
 * Modules read with `get()`, change with `set(patch)` and redraw in `subscribe()`;
 * none of them touches another module's DOM.
 */

import { DEFAULT_IMAGE_WEIGHT } from '../config.js';

/**
 * @typedef {object} ShopState
 * @property {File|null} image            Uploaded query photo.
 * @property {string} query               Search words.
 * @property {number} imageWeight         Photo weight in a photo + words search, 0..1.
 * @property {string} department          Department slug, '' for all.
 * @property {import('../domain/product.js').Product[]|null} results  null before the first search.
 * @property {{mode: string, label: string, reranked: boolean, ms: number}|null} lastSearch
 * @property {Set<string>} categories     Selected category facets.
 * @property {string} sort                Sort key (see domain/sorting.js).
 * @property {boolean} searching
 */

/** @returns {ShopState} */
export function initialState() {
    return {
        image: null,
        query: '',
        imageWeight: DEFAULT_IMAGE_WEIGHT,
        department: '',
        results: null,
        lastSearch: null,
        categories: new Set(),
        sort: 'relevance',
        searching: false,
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
 * Which search the inputs describe.
 * @param {ShopState} state
 * @returns {'hybrid'|'image'|'text'|null}
 */
export function searchMode({ image, query }) {
    const hasText = query.trim() !== '';
    if (image && hasText) return 'hybrid';
    if (image) return 'image';
    return hasText ? 'text' : null;
}
