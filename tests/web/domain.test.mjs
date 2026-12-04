import assert from 'node:assert/strict';
import { test } from 'node:test';

import { categoryFacets, filterByCategories } from '../../web-app/js/domain/facets.js';
import { demoPrice, formatPrice } from '../../web-app/js/domain/pricing.js';
import { productFromDetail, productFromHit, productHref, resolveUrl } from '../../web-app/js/domain/product.js';
import { sortProducts } from '../../web-app/js/domain/sorting.js';

const card = (id, extra = {}) => ({
    product_id: id, product_code: id.slice(0, 7), name: `Name ${id}`, category: 'Hoodie',
    colour: 'Black', department: 'Menswear', image_url: `/api/v1/images/${id}`, ...extra,
});

test('a search hit becomes a product view model', () => {
    const product = productFromHit({ product: card('0111586001'), score: 0.9, sources: ['image', 'text'] }, '/api/v1');
    assert.equal(product.id, '0111586001');
    assert.equal(product.imageUrl, '/api/v1/images/0111586001');
    assert.equal(product.score, 0.9);
    assert.deepEqual(product.sources, ['image', 'text']);
});

test('details add description and photo flag', () => {
    const product = productFromDetail({ ...card('0111586001'), description: 'Soft.', product_group: 'Garment', has_image: true }, '/api/v1');
    assert.equal(product.description, 'Soft.');
    assert.equal(product.hasImage, true);
});

test('image URLs follow an API on another host', () => {
    assert.equal(resolveUrl('/api/v1/images/1', 'https://api.example.com/api/v1'), 'https://api.example.com/api/v1/images/1');
    assert.equal(resolveUrl('/api/v1/images/1', '/api/v1'), '/api/v1/images/1');
});

test('product links are encoded', () => {
    assert.equal(productHref('a&b'), 'product.html?id=a%26b');
});

test('demo price is stable, in range, shared by colourways', () => {
    const price = demoPrice('0111586');
    assert.equal(price, demoPrice('0111586'));
    assert.ok(price >= 9.99 && price <= 94.99);
    const [a, b] = [productFromHit({ product: card('0111586001'), score: 1 }, ''), productFromHit({ product: card('0111586002'), score: 1 }, '')];
    assert.equal(a.price, b.price);
    assert.equal(formatPrice(24.9), '€ 24.90');
});

const products = [
    { id: '1', name: 'Beanie', price: 20, category: 'Hat' },
    { id: '2', name: 'Anorak', price: 50, category: 'Jacket' },
    { id: '3', name: 'Cap', price: 20, category: 'Hat' },
];

test('sorting returns a new array and keeps relevance ties stable', () => {
    assert.deepEqual(sortProducts(products, 'price-asc').map((p) => p.id), ['1', '3', '2']);
    assert.deepEqual(sortProducts(products, 'price-desc').map((p) => p.id), ['2', '1', '3']);
    assert.deepEqual(sortProducts(products, 'name').map((p) => p.id), ['2', '1', '3']);
    assert.deepEqual(sortProducts(products, 'relevance').map((p) => p.id), ['1', '2', '3']);
    assert.deepEqual(products.map((p) => p.id), ['1', '2', '3']);
});

test('category facets count and filter', () => {
    assert.deepEqual(categoryFacets(products), [{ value: 'Hat', count: 2 }, { value: 'Jacket', count: 1 }]);
    assert.deepEqual(filterByCategories(products, new Set(['Jacket'])).map((p) => p.id), ['2']);
    assert.equal(filterByCategories(products, new Set()).length, 3);
});
