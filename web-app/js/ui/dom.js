/**
 * DOM helpers.
 *
 * `h()` builds elements from data with `textContent` and attributes only, never
 * `innerHTML`: product names and descriptions come from a dataset, and the old web app's
 * `innerHTML` templates would have run any markup they contained.
 */

/**
 * Get an element by ID, failing loudly when the HTML and the script disagree.
 * @param {string} id
 * @returns {HTMLElement}
 */
export function byId(id) {
    const element = document.getElementById(id);
    if (!element) throw new Error(`Missing element #${id}`);
    return element;
}

/**
 * Create an element.
 * @param {string} tag
 * @param {Record<string, unknown>} [props] `class`, `text`, `dataset`, `on<Event>` handlers,
 *     or any attribute. `false`, `null` and `undefined` values are skipped.
 * @param {(Node|string|null|false)[]} [children]
 * @returns {HTMLElement}
 */
export function h(tag, props = {}, children = []) {
    const element = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
        if (value === false || value === null || value === undefined) continue;
        if (key === 'class') element.className = String(value);
        else if (key === 'text') element.textContent = String(value);
        else if (key === 'dataset') Object.assign(element.dataset, value);
        else if (key.startsWith('on') && typeof value === 'function') {
            element.addEventListener(key.slice(2).toLowerCase(), value);
        } else element.setAttribute(key, value === true ? '' : String(value));
    }
    for (const child of children) {
        if (child === null || child === false || child === undefined) continue;
        element.append(child);
    }
    return element;
}

/** Show or hide an element (uses the `hidden` attribute). */
export function setVisible(element, visible) {
    element.hidden = !visible;
}

/** Replace all children. */
export function replaceChildren(element, children) {
    element.replaceChildren(...children);
}
