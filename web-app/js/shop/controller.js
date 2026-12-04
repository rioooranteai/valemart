/**
 * Fills the grid: runs the request for the current state and stores the outcome.
 * Only the newest request is applied; answers to superseded ones are dropped.
 */

import { categoryFacets } from '../domain/facets.js';
import { errorMessage } from '../ui/toast.js';
import { requestFor } from './requests.js';

/**
 * @param {object} deps
 * @param {ReturnType<import('./store.js').createStore>} deps.store
 * @param {ReturnType<import('../api/client.js').createApiClient>} deps.api
 * @param {string} deps.apiBase
 * @param {(message: string, type?: string) => void} deps.toast
 * @returns {() => Promise<void>} Reload the grid.
 */
export function createController({ store, api, apiBase, toast }) {
    let latest = 0;

    return async function reload() {
        const id = ++latest;
        const state = store.get();
        const request = requestFor(api, state, apiBase);
        store.set({ loading: true });
        try {
            const { products, reranked } = await request.run();
            if (id !== latest) return;
            // Facets come from an unfiltered list, so choosing a category keeps the others.
            const facets = state.category ? store.get().facets : categoryFacets(products);
            store.set({ results: products, view: { ...request.view, reranked }, facets });
        } catch (error) {
            if (id !== latest) return;
            toast(errorMessage(error), 'error');
            if (store.get().results === null) store.set({ results: [], view: request.view });
        } finally {
            if (id === latest) store.set({ loading: false });
        }
    };
}
