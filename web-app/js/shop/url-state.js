/**
 * Keep the words and department in the address (`?q=…&department=…`), so a search can
 * be shared, reloaded, and reached from the product page's search box. Photos stay in
 * the page.
 */

/** @param {string} search `location.search` */
export function readUrl(search) {
    const params = new URLSearchParams(search);
    return { query: (params.get('q') || '').trim(), department: params.get('department') || '' };
}

/**
 * @param {{query: string, department: string}} state
 * @returns {string} `index.html?…`
 */
export function urlFor({ query, department }) {
    const params = new URLSearchParams();
    if (query) params.set('q', query);
    if (department) params.set('department', department);
    const search = params.toString();
    return search ? `index.html?${search}` : 'index.html';
}

/**
 * @param {ReturnType<import('./store.js').createStore>} store
 * @param {() => void} reload
 */
export function setupUrlSync(store, reload) {
    const write = () => {
        const { submitted, department } = store.get();
        const query = submitted && !submitted.image ? submitted.query.trim() : '';
        const url = urlFor({ query, department });
        if (url !== `index.html${window.location.search}`) window.history.pushState(null, '', url);
    };
    window.addEventListener('popstate', () => {
        const { query, department } = readUrl(window.location.search);
        store.set({ query, department, category: '', image: null, submitted: query ? { image: null, query } : null });
        reload();
    });
    return write;
}
