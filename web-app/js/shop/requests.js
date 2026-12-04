/**
 * Turn the shop state into the API call that fills the grid.
 */

import { SEARCH_TOP_K } from '../config.js';
import { productFromCard, productFromHit } from '../domain/product.js';
import { searchMode } from './store.js';

/**
 * @param {ReturnType<import('../api/client.js').createApiClient>} api
 * @param {import('./store.js').ShopState} state
 * @param {string} apiBase
 * @returns {{view: object, run: () => Promise<{products: object[], reranked: boolean}>}}
 */
export function requestFor(api, state, apiBase) {
    const mode = searchMode(state.submitted);
    const { department, category } = state;
    const common = { topK: SEARCH_TOP_K, department, category };
    const hits = (response) => ({
        products: response.results.map((hit) => productFromHit(hit, apiBase)),
        reranked: response.reranked,
    });

    if (mode === null) {
        // "New in" has no category filter in the API; the grid filters it in the page.
        return {
            view: { kind: 'new-in' },
            run: async () => {
                const response = await api.getNewIn({ department, limit: SEARCH_TOP_K });
                return { products: response.results.map((card) => productFromCard(card, apiBase)), reranked: true };
            },
        };
    }
    const query = state.submitted.query.trim();
    const view = { kind: 'search', mode, query, rerankRequested: mode === 'text' || state.rerank };
    if (mode === 'text') return { view, run: async () => hits(await api.searchText({ ...common, query })) };
    return {
        view,
        run: async () => hits(await api.searchImage({
            ...common,
            image: state.submitted.image,
            textQuery: mode === 'hybrid' ? query : '',
            imageWeight: state.imageWeight,
            rerank: state.rerank,
        })),
    };
}
