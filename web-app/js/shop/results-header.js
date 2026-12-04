/**
 * The line above the grid: what is shown ("New in" or "Search results"), for what, how
 * many items, and the active filter count.
 */

import { departmentBySlug } from '../domain/departments.js';
import { byId, h, replaceChildren, setVisible } from '../ui/dom.js';

/**
 * @param {import('./store.js').ShopState['view']} view
 * @param {string} department
 * @returns {{title: string, subtitle: (string|Node)[]}}
 */
export function headingFor(view, department) {
    if (!view || view.kind === 'new-in') {
        return { title: 'New in', subtitle: [departmentBySlug(department)?.label || ''] };
    }
    const quoted = () => h('strong', { text: `"${view.query}"` });
    if (view.mode === 'text') return { title: 'Search results', subtitle: ['Text search for ', quoted()] };
    if (view.mode === 'image') return { title: 'Search results', subtitle: ['Visual search with your photo'] };
    return { title: 'Search results', subtitle: ['Photo and text search for ', quoted()] };
}

/** @param {import('./store.js').ShopState} state */
export function activeFilterCount({ department, category }) {
    return Number(Boolean(department)) + Number(Boolean(category));
}

/** @param {ReturnType<import('./store.js').createStore>} store */
export function setupResultsHeader(store, visibleCount) {
    store.subscribe((state) => {
        const { title, subtitle } = headingFor(state.view, state.department);
        byId('resultsTitle').textContent = title;
        replaceChildren(byId('resultsSubtitle'), subtitle);
        byId('resultsCount').textContent = state.results ? `${visibleCount(state)} items` : '';
        byId('filterCount').textContent = String(activeFilterCount(state));
        const view = state.view || {};
        setVisible(byId('resultsNotice'), view.kind === 'search' && view.rerankRequested && view.reranked === false);
    });
}
