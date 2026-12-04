/**
 * Toast notifications (one at a time, auto-hide).
 */

const ICONS = {
    success: 'fa-check-circle',
    error: 'fa-exclamation-circle',
    info: 'fa-info-circle',
};
const DURATION_MS = 3500;

/**
 * @param {HTMLElement} root `.toast` element containing `.toast-icon` and `.toast-message`.
 * @returns {(message: string, type?: 'success'|'error'|'info') => void}
 */
export function createToast(root) {
    const icon = root.querySelector('.toast-icon');
    const text = root.querySelector('.toast-message');
    let timer = null;

    return function showToast(message, type = 'info') {
        text.textContent = message;
        icon.className = `toast-icon fas ${ICONS[type] || ICONS.info}`;
        root.className = `toast show ${type}`;
        clearTimeout(timer);
        timer = setTimeout(() => root.classList.remove('show'), DURATION_MS);
    };
}

/**
 * Message for a failed request; adds the request ID so a user report can be traced.
 * @param {unknown} error
 */
export function errorMessage(error) {
    const message = error instanceof Error ? error.message : 'Something went wrong.';
    return error?.requestId ? `${message} (ref ${error.requestId.slice(0, 8)})` : message;
}
