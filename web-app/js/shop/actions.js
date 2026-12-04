/**
 * What the user can do to the grid. Each action updates the state, the address and then
 * reloads the grid; the UI modules call these instead of each other.
 */

/**
 * @param {ReturnType<import('./store.js').createStore>} store
 * @param {() => Promise<void>} reload
 * @param {() => void} writeUrl
 */
export function createActions(store, reload, writeUrl) {
    const apply = (patch) => {
        store.set(patch);
        writeUrl();
        return reload();
    };

    return {
        /** Search with what is in the search bar; an empty bar goes back to "New in". */
        search() {
            const { image, query } = store.get();
            const empty = !image && !query.trim();
            return apply({ submitted: empty ? null : { image, query }, category: '', sort: 'relevance' });
        },
        /** @param {string} query Search these words (example chips, product-page box). */
        searchWords(query) {
            store.set({ query });
            return this.search();
        },
        /** @param {string} department Slug, '' for all. */
        setDepartment(department) {
            return apply({ department, category: '' });
        },
        /** @param {string} category Product type, '' for all. */
        setCategory(category) {
            return apply({ category });
        },
        clearFilters() {
            return apply({ department: '', category: '' });
        },
        /** Re-run the current search with new photo/words settings. */
        refine(patch) {
            store.set(patch);
            return store.get().submitted ? reload() : Promise.resolve();
        },
    };
}
