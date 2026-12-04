/**
 * "Photo and words together": shown when the bar holds a photo and words. The slider
 * runs from "More photo" (left) to "More words" (right); its value is the words' weight.
 */

import { byId, setVisible } from '../ui/dom.js';
import { searchMode } from './store.js';

/** `0.4 / 0.6` (photo / words) */
export function balanceLabel(imageWeight) {
    const photo = Math.round(imageWeight * 10) / 10;
    return `${photo.toFixed(1)} / ${(1 - photo).toFixed(1)}`;
}

/**
 * @param {ReturnType<import('./store.js').createStore>} store
 * @param {ReturnType<import('./actions.js').createActions>} actions
 */
export function setupHybridPanel(store, actions) {
    const slider = byId('balanceSlider');
    const rerank = byId('rerankToggle');
    const submittedHybrid = () => searchMode(store.get().submitted) === 'hybrid';

    slider.addEventListener('input', () => store.set({ imageWeight: 1 - Number(slider.value) }));
    slider.addEventListener('change', () => submittedHybrid() && actions.refine({}));
    rerank.addEventListener('change', () => {
        store.set({ rerank: rerank.checked });
        if (submittedHybrid()) actions.refine({});
    });

    store.subscribe((state) => {
        setVisible(byId('hybridPanel'), searchMode(state) === 'hybrid');
        slider.value = String(Math.round((1 - state.imageWeight) * 10) / 10);
        byId('balanceValue').textContent = balanceLabel(state.imageWeight);
        rerank.checked = state.rerank;
    });
}
