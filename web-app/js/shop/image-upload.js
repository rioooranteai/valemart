/**
 * The photo input: click or drop, validation, preview, remove.
 */

import { UPLOAD_LIMITS } from '../config.js';
import { byId, setVisible } from '../ui/dom.js';

/**
 * Reason a file cannot be uploaded, or null when it can.
 * @param {{type: string, size: number}} file
 */
export function uploadProblem(file) {
    if (!UPLOAD_LIMITS.types.includes(file.type)) return 'Upload a JPEG, PNG or WebP photo.';
    if (file.size > UPLOAD_LIMITS.maxBytes) {
        return `The photo is larger than ${UPLOAD_LIMITS.maxBytes / (1024 * 1024)} MB.`;
    }
    return null;
}

/**
 * @param {ReturnType<import('./store.js').createStore>} store
 * @param {(message: string, type?: string) => void} toast
 */
export function setupImageUpload(store, toast) {
    const input = byId('imageUpload');
    const area = byId('uploadArea');
    const preview = byId('imagePreview');
    const previewImg = byId('previewImg');
    let previewUrl = null;

    function accept(file) {
        const problem = uploadProblem(file);
        if (problem) {
            toast(problem, 'error');
            input.value = '';
            return;
        }
        store.set({ image: file });
    }

    area.addEventListener('click', () => input.click());
    area.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' || event.key === ' ') input.click();
    });
    input.addEventListener('change', () => input.files[0] && accept(input.files[0]));
    area.addEventListener('dragover', (event) => {
        event.preventDefault();
        area.classList.add('dragging');
    });
    area.addEventListener('dragleave', () => area.classList.remove('dragging'));
    area.addEventListener('drop', (event) => {
        event.preventDefault();
        area.classList.remove('dragging');
        const file = event.dataTransfer?.files[0];
        if (file) accept(file);
    });
    byId('removeImage').addEventListener('click', () => {
        input.value = '';
        store.set({ image: null });
    });

    // Redraw the preview when the photo changes (object URLs are released).
    let shown = null;
    store.subscribe(({ image }) => {
        if (image === shown) return;
        shown = image;
        if (previewUrl) URL.revokeObjectURL(previewUrl);
        previewUrl = image ? URL.createObjectURL(image) : null;
        previewImg.src = previewUrl || '';
        setVisible(area, !image);
        setVisible(preview, Boolean(image));
    });
}
