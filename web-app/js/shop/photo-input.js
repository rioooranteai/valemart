/**
 * The photo in the search bar: "Search by photo", paste (Ctrl+V anywhere on the page) or
 * drop onto the bar. A new photo is searched at once; words can then refine it.
 */

import { UPLOAD_LIMITS } from '../config.js';
import { byId, setVisible } from '../ui/dom.js';

/**
 * Reason a file cannot be uploaded, or null when it can.
 * @param {{type: string, size: number}} file
 */
export function uploadProblem(file) {
    if (!UPLOAD_LIMITS.types.includes(file.type)) return 'Use a JPEG, PNG or WebP photo.';
    if (file.size > UPLOAD_LIMITS.maxBytes) {
        return `The photo is larger than ${UPLOAD_LIMITS.maxBytes / (1024 * 1024)} MB.`;
    }
    return null;
}

/** The first image file in a paste or drop, if any. */
export function imageFrom(dataTransfer) {
    return [...(dataTransfer?.files || [])].find((file) => file.type.startsWith('image/')) || null;
}

/**
 * @param {ReturnType<import('./store.js').createStore>} store
 * @param {ReturnType<import('./actions.js').createActions>} actions
 * @param {(message: string, type?: string) => void} toast
 */
export function setupPhotoInput(store, actions, toast) {
    const input = byId('photoInput');
    const bar = byId('searchForm');

    function accept(file) {
        input.value = '';
        const problem = file && uploadProblem(file);
        if (problem) return toast(problem, 'error');
        if (!file) return undefined;
        store.set({ image: file });
        return actions.search();
    }

    byId('photoButton').addEventListener('click', () => input.click());
    input.addEventListener('change', () => accept(input.files[0]));
    document.addEventListener('paste', (event) => {
        const file = imageFrom(event.clipboardData);
        if (file) {
            event.preventDefault();
            accept(file);
        }
    });
    bar.addEventListener('dragover', (event) => {
        event.preventDefault();
        bar.classList.add('dragging');
    });
    bar.addEventListener('dragleave', () => bar.classList.remove('dragging'));
    bar.addEventListener('drop', (event) => {
        event.preventDefault();
        bar.classList.remove('dragging');
        accept(imageFrom(event.dataTransfer));
    });
    byId('removePhoto').addEventListener('click', () => store.set({ image: null }));

    let shown = null;
    let url = null;
    store.subscribe(({ image }) => {
        if (image === shown) return;
        shown = image;
        if (url) URL.revokeObjectURL(url);
        url = image ? URL.createObjectURL(image) : null;
        byId('photoThumb').src = url || '';
        setVisible(byId('photoChip'), Boolean(image));
    });
}
