/**
 * Favourites and bag, kept in the browser (localStorage). A demo store: nothing is sent
 * to the API. Listeners redraw counters and heart buttons when either list changes.
 */

const KEYS = { favourites: 'valemart.favourites', bag: 'valemart.bag' };

function read(key, storage) {
    try {
        const value = JSON.parse(storage.getItem(key) || '[]');
        return Array.isArray(value) ? value : [];
    } catch {
        return [];
    }
}

/**
 * @param {Storage} [storage] Injected in tests.
 */
export function createSaved(storage = globalThis.localStorage) {
    const listeners = new Set();
    const lists = { favourites: read(KEYS.favourites, storage), bag: read(KEYS.bag, storage) };

    function write(name) {
        try {
            storage.setItem(KEYS[name], JSON.stringify(lists[name]));
        } catch { /* private mode or full storage: keep the in-memory list */ }
        listeners.forEach((listener) => listener());
    }

    return {
        isFavourite: (productId) => lists.favourites.includes(productId),
        /** @returns {boolean} Whether the product is a favourite now. */
        toggleFavourite(productId) {
            const on = !lists.favourites.includes(productId);
            lists.favourites = on ? [...lists.favourites, productId] : lists.favourites.filter((id) => id !== productId);
            write('favourites');
            return on;
        },
        addToBag(productId, size) {
            lists.bag = [...lists.bag, { productId, size }];
            write('bag');
        },
        bagCount: () => lists.bag.length,
        subscribe(listener) {
            listeners.add(listener);
            return () => listeners.delete(listener);
        },
    };
}
