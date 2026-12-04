/**
 * The search inputs: words, photo weight (only for photo + words) and the search button.
 */

import { byId, setVisible } from '../ui/dom.js';
import { searchMode } from './store.js';

/**
 * @param {ReturnType<import('./store.js').createStore>} store
 * @param {() => void} onSearch
 */
export function setupSearchForm(store, onSearch) {
    const text = byId('textSearch');
    const weight = byId('imageWeight');
    const weightValue = byId('imageWeightValue');
    const hybrid = byId('hybridSettings');
    const button = byId('searchBtn');
    const buttonLabel = button.querySelector('.search-btn-label');

    weight.value = String(store.get().imageWeight);
    text.addEventListener('input', () => store.set({ query: text.value }));
    text.addEventListener('keydown', (event) => {
        if (event.key === 'Enter') onSearch();
    });
    weight.addEventListener('input', () => store.set({ imageWeight: Number(weight.value) }));
    button.addEventListener('click', onSearch);

    store.subscribe((state) => {
        const mode = searchMode(state);
        setVisible(hybrid, mode === 'hybrid');
        const photoPercent = Math.round(state.imageWeight * 100);
        weightValue.textContent = `${photoPercent}% photo · ${100 - photoPercent}% words`;
        button.disabled = state.searching || mode === null;
        buttonLabel.textContent = state.searching ? 'Searching…' : 'Search products';
    });
}
