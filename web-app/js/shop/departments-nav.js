/**
 * Department links in the header. On the shop page they filter the grid in place (the
 * photo and words stay); elsewhere they are plain links to `index.html?department=…`.
 */

import { byId } from '../ui/dom.js';
import { markDepartment } from '../ui/header.js';

/**
 * @param {ReturnType<import('./store.js').createStore>} store
 * @param {ReturnType<import('./actions.js').createActions>} actions
 */
export function setupDepartmentsNav(store, actions) {
    byId('navLinks').addEventListener('click', (event) => {
        const link = event.target.closest('a[data-department]');
        if (!link) return;
        event.preventDefault();
        actions.setDepartment(link.dataset.department);
    });
    store.subscribe(({ department }) => markDepartment(department));
}
