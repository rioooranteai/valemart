import assert from 'node:assert/strict';
import { test } from 'node:test';

import { pickOthers } from '../../web-app/js/product/recommendations.js';
import { uploadProblem } from '../../web-app/js/shop/image-upload.js';
import { visibleProducts } from '../../web-app/js/shop/results-view.js';
import { requestFor } from '../../web-app/js/shop/search-controller.js';
import { createStore, initialState, searchMode } from '../../web-app/js/shop/store.js';

test('search mode follows the inputs', () => {
    const image = new Blob(['x']);
    assert.equal(searchMode({ image: null, query: '  ' }), null);
    assert.equal(searchMode({ image: null, query: 'hoodie' }), 'text');
    assert.equal(searchMode({ image, query: '' }), 'image');
    assert.equal(searchMode({ image, query: 'black' }), 'hybrid');
});

test('store notifies subscribers with the merged state', () => {
    const store = createStore(initialState());
    const seen = [];
    store.subscribe((s) => seen.push(s.query));
    store.set({ query: 'beanie' });
    assert.deepEqual(seen, ['beanie']);
    assert.equal(store.get().imageWeight, 0.7);
});

test('requestFor picks the endpoint and passes the department', async () => {
    const calls = [];
    const api = new Proxy({}, { get: (_, name) => (args) => { calls.push([name, args]); return Promise.resolve({}); } });
    const image = new Blob(['x']);
    const state = { ...initialState(), query: ' in black ', image, department: 'men', imageWeight: 0.4 };
    const request = requestFor(api, state);
    await request.run();
    assert.equal(request.mode, 'hybrid');
    assert.equal(calls[0][0], 'searchHybrid');
    assert.equal(calls[0][1].query, 'in black');
    assert.equal(calls[0][1].imageWeight, 0.4);
    assert.equal(calls[0][1].department, 'men');
    assert.equal(requestFor(api, initialState()), null);
});

test('upload validation mirrors the API limits', () => {
    assert.equal(uploadProblem({ type: 'image/jpeg', size: 1000 }), null);
    assert.match(uploadProblem({ type: 'image/gif', size: 1000 }), /JPEG, PNG or WebP/);
    assert.match(uploadProblem({ type: 'image/png', size: 11 * 1024 * 1024 }), /10 MB/);
});

test('visible products = results, filtered by category, then sorted', () => {
    const results = [
        { id: '1', name: 'B', price: 30, category: 'Hat' },
        { id: '2', name: 'A', price: 10, category: 'Hat' },
        { id: '3', name: 'C', price: 20, category: 'Bag' },
    ];
    const state = { ...initialState(), results, categories: new Set(['Hat']), sort: 'price-asc' };
    assert.deepEqual(visibleProducts(state).map((p) => p.id), ['2', '1']);
    assert.deepEqual(visibleProducts(initialState()), []);
});

test('recommendation rows skip the product, duplicates and the other row', () => {
    const items = ['1', '2', '2', '3', '4'].map((id) => ({ id }));
    assert.deepEqual(pickOthers(items, new Set(['1', '3']), 5).map((p) => p.id), ['2', '4']);
    assert.deepEqual(pickOthers(items, new Set(), 2).map((p) => p.id), ['1', '2']);
});
