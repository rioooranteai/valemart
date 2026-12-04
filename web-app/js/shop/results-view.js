/**
 * Results area: header (count, mode, query, sort), product grid, empty and no-result
 * states. Derives the visible list from the state: results → category filter → sort.
 */

import { filterByCategories } from '../domain/facets.js';
import { SORT_OPTIONS, sortProducts } from '../domain/sorting.js';
import { byId, h, replaceChildren, setVisible } from '../ui/dom.js';
import { productCard } from '../ui/product-card.js';

const MODE_LABELS = { text: 'Words', image: 'Photo', hybrid: 'Photo + words' };

/**
 * Products to show for a state.
 * @param {import('./store.js').ShopState} state
 */
export function visibleProducts({ results, categories, sort }) {
    return sortProducts(filterByCategories(results || [], categories), sort);
}

/** @param {ReturnType<import('./store.js').createStore>} store */
export function setupResultsView(store) {
    const header = byId('resultsHeader');
    const count = byId('resultsCount');
    const modeBadge = byId('searchModeBadge');
    const queryText = byId('searchQuery');
    const notice = byId('resultsNotice');
    const grid = byId('productsGrid');
    const empty = byId('emptyState');
    const noResults = byId('noResults');
    const sortSelect = byId('sortSelect');

    replaceChildren(sortSelect, SORT_OPTIONS.map(({ key, label }) => h('option', { value: key }, [label])));
    sortSelect.addEventListener('change', () => store.set({ sort: sortSelect.value }));

    let previous = {};
    store.subscribe((state) => {
        const { results, categories, sort, lastSearch } = state;
        if (results === previous.results && categories === previous.categories && sort === previous.sort) return;
        const scrollToTop = results !== previous.results && results !== null;
        previous = { results, categories, sort };

        const products = visibleProducts(state);
        setVisible(empty, results === null);
        setVisible(header, results !== null);
        setVisible(noResults, results !== null && products.length === 0);
        sortSelect.value = sort;

        if (lastSearch) {
            count.textContent = `${products.length} product${products.length === 1 ? '' : 's'}`;
            modeBadge.textContent = MODE_LABELS[lastSearch.mode] || lastSearch.mode;
            queryText.textContent = lastSearch.label;
            setVisible(notice, !lastSearch.reranked);
        }
        replaceChildren(grid, products.map(productCard));
        if (scrollToTop) header.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
}
