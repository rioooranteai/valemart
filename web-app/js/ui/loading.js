/**
 * Full-page loading overlay.
 * @param {HTMLElement} overlay
 */
export function createLoading(overlay) {
    return {
        show: () => overlay.classList.add('show'),
        hide: () => overlay.classList.remove('show'),
    };
}
