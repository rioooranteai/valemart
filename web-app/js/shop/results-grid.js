/**
 * The product grid, its sort and grid-size controls, and the loading / empty states.
 */

import { SORT_OPTIONS, sortProducts } from '../domain/sorting.js';
import { byId, h, replaceChildren, setVisible } from '../ui/dom.js';
import { productCard } from '../ui/product-card.js';

const COLUMN_CHOICES = Object.freeze([
    { columns: 4, icon: 'fa-square', label: 'Large photos' },
    { columns: 8, icon: 'fa-table-cells-large', label: 'Medium photos' },
    { columns: 10, icon: 'fa-table-cells', label: 'Small photos' },
]);

/**
 * Products as shown: "New in" is narrowed by category here (searches are narrowed in the
 * index), then sorted.
 * @param {import('./store.js').ShopState} state
 */
export function visibleProducts({ results, view, category, sort }) {
    const narrowed = view?.kind === 'new-in' && category
        ? (results || []).filter((p) => p.category === category)
        : results || [];
    return sortProducts(narrowed, sort);
}

/**
 * @param {ReturnType<import('./store.js').createStore>} store
 * @param {ReturnType<import('../ui/saved.js').createSaved>} saved
 */
export function setupResultsGrid(store, saved) {
    const grid = byId('productGrid');
    const sort = byId('sortSelect');
    sort.append(...SORT_OPTIONS.map(({ key, label }) => h('option', { value: key, text: label })));
    sort.addEventListener('change', () => store.set({ sort: sort.value }));

    const density = byId('density');
    const buttons = COLUMN_CHOICES.map(({ columns, icon, label }) => h('button', {
        type: 'button', 'aria-label': label, onClick: () => store.set({ columns }),
    }, [h('i', { class: `fa-solid ${icon}`, 'aria-hidden': 'true' })]));
    density.append(...buttons);

    let drawn = null;
    store.subscribe((state) => {
        sort.value = state.sort;
        grid.dataset.columns = String(state.columns);
        buttons.forEach((b, i) => b.setAttribute('aria-pressed', String(COLUMN_CHOICES[i].columns === state.columns)));
        grid.classList.toggle('loading', state.loading);

        const products = visibleProducts(state);
        const key = [state.results, state.sort, state.category, state.view];
        if (drawn && key.every((part, i) => part === drawn[i])) return; // nothing new to draw
        drawn = key;
        const best = state.view?.kind === 'search' && state.sort === 'relevance';
        replaceChildren(grid, products.map((p, i) => productCard(p, { saved, bestMatch: best && i === 0 })));
        drawState(state, products.length);
    });
}

function drawState({ results, loading }, count) {
    const box = byId('gridState');
    const message = results === null
        ? (loading ? ['Loading products…', ''] : null)
        : count === 0 ? ['No products found', 'Try other words, another department, or fewer filters.'] : null;
    setVisible(box, Boolean(message));
    if (message) replaceChildren(box, [h('h3', { text: message[0] }), message[1] && h('p', { text: message[1] })]);
}
