import assert from 'node:assert/strict';
import { test } from 'node:test';

import { swatchColour } from '../../web-app/js/domain/colours.js';
import { demoRating, sizesFor } from '../../web-app/js/domain/demo-details.js';
import { departmentByIndexGroup, departmentBySlug } from '../../web-app/js/domain/departments.js';
import { categoryFacets } from '../../web-app/js/domain/facets.js';
import { demoPrice, formatPrice } from '../../web-app/js/domain/pricing.js';
import { productFromDetail, productFromHit, productHref, resolveUrl } from '../../web-app/js/domain/product.js';
import { SORT_OPTIONS, sortProducts } from '../../web-app/js/domain/sorting.js';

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

test('demo price: stable whole dollars, shared by colourways', () => {
    const price = demoPrice('0111586');
    assert.equal(price, demoPrice('0111586'));
    assert.ok(Number.isInteger(price) && price >= 20 && price <= 95);
    const [a, b] = [productFromHit({ product: card('0111586001'), score: 1 }, ''), productFromHit({ product: card('0111586002'), score: 1 }, '')];
    assert.equal(a.price, b.price);
    assert.equal(formatPrice(41), '$41.00');
});

test('demo rating and sizes', () => {
    const { rating, reviews } = demoRating('0111586');
    assert.ok(rating >= 3.8 && rating <= 4.9 && reviews >= 12);
    assert.deepEqual(demoRating('0111586'), { rating, reviews });
    assert.deepEqual([...sizesFor('Garment Upper body')], ['XS', 'S', 'M', 'L', 'XL']);
    assert.equal(sizesFor('Shoes')[0], '37');
    assert.deepEqual([...sizesFor('Accessories')], ['One size']);
});

test('swatch colours cover H&M colour names', () => {
    assert.equal(swatchColour('Black'), '#111111');
    assert.equal(swatchColour('Yellowish Brown'), '#9c6b30');
    assert.notEqual(swatchColour('Dark Blue'), swatchColour('Light Blue'));
    assert.match(swatchColour('Other Pink'), /^#[0-9a-f]{6}$/);
    assert.equal(swatchColour('Unknown'), '#cfcfcf');
});

test('departments map slugs and index groups', () => {
    assert.equal(departmentBySlug('kids').indexGroup, 'Baby/Children');
    assert.equal(departmentByIndexGroup('Menswear').slug, 'men');
    assert.equal(departmentBySlug('pets'), null);
});

const products = [
    { id: '1', name: 'Beanie', price: 20, category: 'Hat' },
    { id: '2', name: 'Anorak', price: 50, category: 'Jacket' },
    { id: '3', name: 'Cap', price: 20, category: 'Hat' },
];

test('sorting: "Best match" keeps the API order; ties stay stable', () => {
    assert.equal(SORT_OPTIONS[0].label, 'Best match');
    assert.deepEqual(sortProducts(products, 'price-asc').map((p) => p.id), ['1', '3', '2']);
    assert.deepEqual(sortProducts(products, 'price-desc').map((p) => p.id), ['2', '1', '3']);
    assert.deepEqual(sortProducts(products, 'name').map((p) => p.id), ['2', '1', '3']);
    assert.deepEqual(sortProducts(products, 'relevance').map((p) => p.id), ['1', '2', '3']);
    assert.deepEqual(products.map((p) => p.id), ['1', '2', '3']);
});

test('category facets count, most frequent first', () => {
    assert.deepEqual(categoryFacets(products), [{ value: 'Hat', count: 2 }, { value: 'Jacket', count: 1 }]);
});
