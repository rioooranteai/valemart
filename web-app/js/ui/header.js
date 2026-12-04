/**
 * Site header: highlights the current department and keeps the bag counter current.
 */

import { byId } from './dom.js';

/**
 * Mark the navigation link of a department (`''` = New in) as current.
 * @param {string} department
 */
export function markDepartment(department) {
    for (const link of byId('navLinks').querySelectorAll('a[data-department]')) {
        const current = link.dataset.department === department;
        link.classList.toggle('active', current);
        if (current) link.setAttribute('aria-current', 'page');
        else link.removeAttribute('aria-current');
    }
}

/** @param {ReturnType<import('./saved.js').createSaved>} saved */
export function setupBagCounter(saved) {
    const counter = byId('bagCount');
    const draw = () => { counter.textContent = String(saved.bagCount()); };
    saved.subscribe(draw);
    draw();
}
