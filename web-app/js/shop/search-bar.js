/**
 * The search bar: words, submit, and the example searches under it.
 */

import { EXAMPLE_QUERIES } from '../config.js';
import { byId, h } from '../ui/dom.js';

const PLACEHOLDER = {
    empty: 'Describe a product, or paste an image',
    withPhoto: 'Add words to refine, or press Search',
};

/**
 * @param {ReturnType<import('./store.js').createStore>} store
 * @param {ReturnType<import('./actions.js').createActions>} actions
 */
export function setupSearchBar(store, actions) {
    const form = byId('searchForm');
    const input = byId('searchInput');

    input.addEventListener('input', () => store.set({ query: input.value }));
    form.addEventListener('submit', (event) => {
        event.preventDefault();
        actions.search();
    });

    byId('tryRow').append(...EXAMPLE_QUERIES.map((query) => h('button', {
        type: 'button',
        class: 'try-chip',
        text: query,
        onClick: () => actions.searchWords(query),
    })));

    store.subscribe(({ query, image }) => {
        if (input.value !== query) input.value = query;
        input.placeholder = image ? PLACEHOLDER.withPhoto : PLACEHOLDER.empty;
    });
}
