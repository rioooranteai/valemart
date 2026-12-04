/**
 * Runs a search from the current state and stores the outcome.
 */

import { SEARCH_TOP_K } from '../config.js';
import { productFromHit } from '../domain/product.js';
import { errorMessage } from '../ui/toast.js';
import { searchMode } from './store.js';

/**
 * Turn the state into an API call.
 * @param {ReturnType<import('../api/client.js').createApiClient>} api
 * @param {import('./store.js').ShopState} state
 */
export function requestFor(api, state) {
    const mode = searchMode(state);
    const query = state.query.trim();
    const common = { topK: SEARCH_TOP_K, department: state.department };
    if (mode === 'hybrid') {
        return { mode, label: `“${query}” + photo`, run: () => api.searchHybrid({ ...common, image: state.image, query, imageWeight: state.imageWeight }) };
    }
    if (mode === 'image') return { mode, label: 'Your photo', run: () => api.searchImage({ ...common, image: state.image }) };
    if (mode === 'text') return { mode, label: `“${query}”`, run: () => api.searchText({ ...common, query }) };
    return null;
}

/**
 * @param {object} deps
 * @param {ReturnType<import('./store.js').createStore>} deps.store
 * @param {ReturnType<import('../api/client.js').createApiClient>} deps.api
 * @param {string} deps.apiBase
 * @param {{show: () => void, hide: () => void}} deps.loading
 * @param {(message: string, type?: string) => void} deps.toast
 * @returns {{search: () => Promise<void>, repeat: () => Promise<void>}}
 */
export function createSearchController({ store, api, apiBase, loading, toast }) {
    let current = 0; // ignore answers to searches that were superseded

    async function search() {
        const request = requestFor(api, store.get());
        if (!request) {
            toast('Type what you are looking for, or add a photo.', 'info');
            return;
        }
        const id = ++current;
        store.set({ searching: true });
        loading.show();
        const started = performance.now();
        try {
            const response = await request.run();
            if (id !== current) return;
            store.set({
                results: response.results.map((hit) => productFromHit(hit, apiBase)),
                categories: new Set(),
                lastSearch: {
                    mode: request.mode,
                    label: request.label,
                    reranked: response.reranked,
                    ms: performance.now() - started,
                },
            });
        } catch (error) {
            if (id === current) toast(errorMessage(error), 'error');
        } finally {
            if (id === current) {
                store.set({ searching: false });
                loading.hide();
            }
        }
    }

    /** Repeat the last search with the current inputs (e.g. after a department change). */
    function repeat() {
        return store.get().lastSearch ? search() : Promise.resolve();
    }

    return { search, repeat };
}
