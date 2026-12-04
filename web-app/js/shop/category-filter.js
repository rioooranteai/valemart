/**
 * Category facets of the current results (client-side; no new search) and the active
 * filter count badge.
 */

import { categoryFacets } from '../domain/facets.js';
import { byId, h, replaceChildren, setVisible } from '../ui/dom.js';

/** @param {ReturnType<import('./store.js').createStore>} store */
export function setupCategoryFilter(store) {
    const container = byId('categoryFacets');
    const hint = byId('categoryHint');
    const badge = byId('filtersCount');
    let renderedFor = null;

    function toggle(category, checked) {
        const categories = new Set(store.get().categories);
        if (checked) categories.add(category);
        else categories.delete(category);
        store.set({ categories });
    }

    function facet({ value, count }, selected) {
        const input = h('input', { type: 'checkbox', value, checked: selected.has(value) });
        input.addEventListener('change', () => toggle(value, input.checked));
        return h('label', { class: 'checkbox-label' }, [
            input,
            h('span', { class: 'checkbox-custom' }),
            h('span', { text: value }),
            h('span', { class: 'facet-count', text: String(count) }),
        ]);
    }

    store.subscribe(({ results, categories, department }) => {
        badge.textContent = String(categories.size + (department ? 1 : 0));
        if (results === renderedFor) return; // only rebuild for new results
        renderedFor = results;
        const facets = results ? categoryFacets(results) : [];
        setVisible(hint, facets.length === 0);
        replaceChildren(container, facets.map((f) => facet(f, categories)));
    });
}
