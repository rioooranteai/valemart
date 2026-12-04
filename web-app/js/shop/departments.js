/**
 * Department pills (Women, Men, …). A department is a server-side filter: changing it
 * repeats the last search.
 */

import { byId, h, replaceChildren } from '../ui/dom.js';

/**
 * @param {ReturnType<import('./store.js').createStore>} store
 * @param {ReturnType<import('../api/client.js').createApiClient>} api
 * @param {() => void} onChange Called after the department changed.
 */
export async function setupDepartments(store, api, onChange) {
    const container = byId('departmentPills');
    let departments = [];
    try {
        departments = await api.getDepartments();
    } catch {
        container.textContent = 'Departments are unavailable.';
        return;
    }

    function pill(slug, label) {
        return h('button', {
            type: 'button',
            class: 'category-pill',
            dataset: { department: slug },
            onClick: () => {
                if (store.get().department === slug) return;
                store.set({ department: slug });
                onChange();
            },
        }, [label]);
    }

    replaceChildren(container, [pill('', 'All'), ...departments.map((d) => pill(d.slug, d.label))]);
    const render = ({ department }) => {
        container.querySelectorAll('.category-pill').forEach((button) => {
            const active = button.dataset.department === department;
            button.classList.toggle('active', active);
            button.setAttribute('aria-pressed', String(active));
        });
    };
    store.subscribe(render);
    render(store.get());
}
