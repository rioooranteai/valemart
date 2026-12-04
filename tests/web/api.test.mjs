// Run: node --test tests/web/
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { createApiClient } from '../../web-app/js/api/client.js';
import { ApiError, errorFromResponse } from '../../web-app/js/api/errors.js';
import { createHttp } from '../../web-app/js/api/http.js';

function fakeFetch(status, body) {
    const calls = [];
    const fetchImpl = async (url, init) => {
        calls.push({ url, init });
        return { ok: status < 400, status, json: async () => body };
    };
    return { calls, fetchImpl };
}

test('error envelope becomes an ApiError with request id', () => {
    const error = errorFromResponse(400, {
        error: { code: 'UNKNOWN_DEPARTMENT', message: 'Unknown department.', request_id: 'abc', retryable: false },
    });
    assert.ok(error instanceof ApiError);
    assert.equal(error.code, 'UNKNOWN_DEPARTMENT');
    assert.equal(error.message, 'Unknown department.');
    assert.equal(error.requestId, 'abc');
    assert.equal(error.status, 400);
});

test('non-envelope 5xx is retryable with a generic message', () => {
    const error = errorFromResponse(502, null);
    assert.equal(error.code, 'HTTP_502');
    assert.equal(error.retryable, true);
});

test('network failure becomes NETWORK_ERROR', async () => {
    const http = createHttp('/api/v1', async () => { throw new TypeError('Failed to fetch'); });
    await assert.rejects(http.get('/departments'), (e) => e.code === 'NETWORK_ERROR' && e.status === 0);
});

test('text search posts JSON to the v1 endpoint', async () => {
    const { calls, fetchImpl } = fakeFetch(200, { results: [] });
    const api = createApiClient(createHttp('/api/v1', fetchImpl));
    await api.searchText({ query: 'black beanie', topK: 24, department: 'men' });
    assert.equal(calls[0].url, '/api/v1/search/text');
    assert.equal(calls[0].init.method, 'POST');
    assert.deepEqual(JSON.parse(calls[0].init.body), { query: 'black beanie', top_k: 24, department: 'men', category: null });
});

test('hybrid search sends multipart fields', async () => {
    const { calls, fetchImpl } = fakeFetch(200, { results: [] });
    const api = createApiClient(createHttp('/api/v1', fetchImpl));
    const image = new Blob(['x'], { type: 'image/jpeg' });
    await api.searchHybrid({ image, query: 'in black', imageWeight: 0.6, topK: 24, department: '' });
    const form = calls[0].init.body;
    assert.equal(calls[0].url, '/api/v1/search/hybrid');
    assert.equal(form.get('query'), 'in black');
    assert.equal(form.get('image_weight'), '0.6');
    assert.equal(form.has('department'), false);
});

test('recommendations encode the id and pass top_k', async () => {
    const { calls, fetchImpl } = fakeFetch(200, { results: [] });
    await createApiClient(createHttp('/api/v1', fetchImpl)).getRecommendations('0111586001', 6);
    assert.equal(calls[0].url, '/api/v1/products/0111586001/recommendations?top_k=6');
});

test('API errors are thrown, not returned', async () => {
    const { fetchImpl } = fakeFetch(404, { error: { code: 'PRODUCT_NOT_FOUND', message: 'This product does not exist.' } });
    const api = createApiClient(createHttp('/api/v1', fetchImpl));
    await assert.rejects(api.getProduct('0999999001'), { code: 'PRODUCT_NOT_FOUND' });
});
