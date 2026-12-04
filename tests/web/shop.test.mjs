import assert from 'node:assert/strict';
import { test } from 'node:test';

import { balanceLabel } from '../../web-app/js/shop/hybrid-panel.js';
import { imageFrom, uploadProblem } from '../../web-app/js/shop/photo-input.js';
import { requestFor } from '../../web-app/js/shop/requests.js';
import { activeFilterCount, headingFor } from '../../web-app/js/shop/results-header.js';
import { visibleProducts } from '../../web-app/js/shop/results-grid.js';
import { createStore, initialState, searchMode } from '../../web-app/js/shop/store.js';
import { readUrl, urlFor } from '../../web-app/js/shop/url-state.js';
import { createSaved } from '../../web-app/js/ui/saved.js';

const image = new Blob(['x'], { type: 'image/png' });

test('search mode follows what was submitted', () => {
    assert.equal(searchMode(null), null);
    assert.equal(searchMode({ image: null, query: '  ' }), null);
    assert.equal(searchMode({ image: null, query: 'hoodie' }), 'text');
    assert.equal(searchMode({ image, query: '' }), 'image');
    assert.equal(searchMode({ image, query: 'black' }), 'hybrid');
});

function recordingApi() {
    const calls = [];
    const record = (name) => async (args) => { calls.push([name, args]); return { results: [], reranked: true }; };
    return { calls, api: { searchText: record('text'), searchImage: record('image'), getNewIn: record('newIn') } };
}

test('nothing submitted loads New in for the department', async () => {
    const { calls, api } = recordingApi();
    const request = requestFor(api, { ...initialState(), department: 'women' }, '/api/v1');
    assert.deepEqual(request.view, { kind: 'new-in' });
    await request.run();
    assert.deepEqual(calls, [['newIn', { department: 'women', limit: 24 }]]);
});

test('photo + words become one image request with the words settings', async () => {
    const { calls, api } = recordingApi();
    const state = { ...initialState(), submitted: { image, query: ' black ' }, imageWeight: 0.4, rerank: false, category: 'Hoodie' };
    const request = requestFor(api, state, '/api/v1');
    assert.equal(request.view.mode, 'hybrid');
    assert.equal(request.view.rerankRequested, false);
    await request.run();
    assert.equal(calls[0][0], 'image');
    assert.deepEqual({ ...calls[0][1], image: null }, {
        topK: 24, department: '', category: 'Hoodie', image: null, textQuery: 'black', imageWeight: 0.4, rerank: false,
    });
});

test('words alone search text', async () => {
    const { calls, api } = recordingApi();
    await requestFor(api, { ...initialState(), submitted: { image: null, query: 'beanie' } }, '').run();
    assert.equal(calls[0][0], 'text');
    assert.equal(calls[0][1].query, 'beanie');
});

test('headings match the portfolio wording', () => {
    // headingFor builds a <strong> for the quoted words; a minimal element is enough here.
    globalThis.document = { createElement: () => ({ setAttribute() {}, append() {} }) };
    try {
        assert.deepEqual(headingFor(null, 'women'), { title: 'New in', subtitle: ['Women'] });
        assert.deepEqual(headingFor({ kind: 'search', mode: 'image' }, '').subtitle, ['Visual search with your photo']);
        const hybrid = headingFor({ kind: 'search', mode: 'hybrid', query: 'black' }, '');
        assert.equal(hybrid.title, 'Search results');
        assert.equal(hybrid.subtitle[0], 'Photo and text search for ');
        assert.equal(hybrid.subtitle[1].textContent, '"black"');
        assert.equal(headingFor({ kind: 'search', mode: 'text', query: 'x' }, '').subtitle[0], 'Text search for ');
    } finally {
        delete globalThis.document;
    }
});

test('filter count: department and category', () => {
    assert.equal(activeFilterCount({ department: '', category: '' }), 0);
    assert.equal(activeFilterCount({ department: 'women', category: 'Hoodie' }), 2);
});

test('New in is narrowed by category in the page, searches are not', () => {
    const results = [{ id: '1', category: 'Hat', price: 30 }, { id: '2', category: 'Coat', price: 20 }];
    const base = { results, category: 'Hat', sort: 'relevance' };
    assert.deepEqual(visibleProducts({ ...base, view: { kind: 'new-in' } }).map((p) => p.id), ['1']);
    assert.deepEqual(visibleProducts({ ...base, view: { kind: 'search' } }).map((p) => p.id), ['1', '2']);
    assert.deepEqual(visibleProducts({ ...base, category: '', sort: 'price-asc', view: { kind: 'new-in' } }).map((p) => p.id), ['2', '1']);
});

test('balance label reads photo / words', () => {
    assert.equal(balanceLabel(0.4), '0.4 / 0.6');
    assert.equal(balanceLabel(1), '1.0 / 0.0');
});

test('uploads: type, size, and the first image of a paste', () => {
    assert.equal(uploadProblem({ type: 'image/gif', size: 1 }), 'Use a JPEG, PNG or WebP photo.');
    assert.match(uploadProblem({ type: 'image/png', size: 11 * 1024 * 1024 }), /10 MB/);
    assert.equal(uploadProblem({ type: 'image/webp', size: 1 }), null);
    const text = { type: 'text/plain' };
    assert.equal(imageFrom({ files: [text, image] }), image);
    assert.equal(imageFrom({ files: [text] }), null);
    assert.equal(imageFrom(undefined), null);
});

test('the address keeps words and department', () => {
    assert.deepEqual(readUrl('?q=+black+beanie+&department=men'), { query: 'black beanie', department: 'men' });
    assert.equal(urlFor({ query: 'black beanie', department: '' }), 'index.html?q=black+beanie');
    assert.equal(urlFor({ query: '', department: '' }), 'index.html');
});

test('store notifies subscribers with the merged state', () => {
    const store = createStore({ a: 1, b: 2 });
    const seen = [];
    store.subscribe((s) => seen.push(s));
    store.set({ b: 3 });
    assert.deepEqual(seen, [{ a: 1, b: 3 }]);
});

test('favourites and bag persist in storage', () => {
    const memory = new Map();
    const storage = { getItem: (k) => memory.get(k) ?? null, setItem: (k, v) => memory.set(k, v) };
    const saved = createSaved(storage);
    let changes = 0;
    saved.subscribe(() => { changes += 1; });
    assert.equal(saved.toggleFavourite('0111586001'), true);
    saved.addToBag('0111586001', 'M');
    const again = createSaved(storage);
    assert.equal(again.isFavourite('0111586001'), true);
    assert.equal(again.bagCount(), 1);
    assert.equal(again.toggleFavourite('0111586001'), false);
    assert.equal(changes, 2);
});
