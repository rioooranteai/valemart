/**
 * The "Filter" drawer: department and category. Both narrow a search inside Pinecone;
 * the drawer only collects the choice (see actions.js).
 */

import { DEPARTMENTS } from '../domain/departments.js';
import { byId, h, replaceChildren } from '../ui/dom.js';

function radio(name, value, label, checked, onChange, count) {
    return h('label', { class: 'option' }, [
        h('input', { type: 'radio', name, value, checked, onChange }),
        h('span', { text: label }),
        count !== undefined && h('span', { class: 'option-count', text: String(count) }),
    ]);
}

/**
 * @param {ReturnType<import('./store.js').createStore>} store
 * @param {ReturnType<import('./actions.js').createActions>} actions
 */
export function setupFilterDrawer(store, actions) {
    const drawer = byId('filterDrawer');
    const open = (visible) => { drawer.hidden = !visible; };
    byId('filterButton').addEventListener('click', () => open(true));
    drawer.addEventListener('click', (event) => {
        if (event.target.closest('[data-close]')) open(false);
    });
    document.addEventListener('keydown', (event) => event.key === 'Escape' && open(false));
    byId('clearFilters').addEventListener('click', () => actions.clearFilters());

    let drawn = null;
    store.subscribe(({ department, category, facets }) => {
        if (drawn && drawn[0] === department && drawn[1] === category && drawn[2] === facets) return;
        drawn = [department, category, facets];
        replaceChildren(byId('departmentOptions'), [
            radio('department', '', 'All', !department, () => actions.setDepartment('')),
            ...DEPARTMENTS.map((d) => radio('department', d.slug, d.label, department === d.slug, () => actions.setDepartment(d.slug))),
        ]);
        byId('categoryHint').hidden = facets.length > 0;
        replaceChildren(byId('categoryOptions'), facets.length === 0 ? [] : [
            radio('category', '', 'All', !category, () => actions.setCategory('')),
            ...facets.map((f) => radio('category', f.value, f.value, category === f.value, () => actions.setCategory(f.value), f.count)),
        ]);
    });
}
