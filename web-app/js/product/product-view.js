/**
 * The product itself: photo, name, price, rating, colour, description and details.
 */

import { swatchColour } from '../domain/colours.js';
import { demoRating } from '../domain/demo-details.js';
import { departmentByIndexGroup } from '../domain/departments.js';
import { formatPrice } from '../domain/pricing.js';
import { byId, h, replaceChildren } from '../ui/dom.js';
import { markDepartment } from '../ui/header.js';

function breadcrumb(product) {
    const department = departmentByIndexGroup(product.department);
    if (department) {
        const link = byId('breadcrumbDepartment');
        link.textContent = department.label;
        link.href = `index.html?department=${department.slug}`;
        link.hidden = false;
        byId('breadcrumbSep').hidden = false;
        markDepartment(department.slug);
    }
    byId('breadcrumbTitle').textContent = product.name;
}

function rating(product) {
    const { rating: value, reviews } = demoRating(product.code);
    const stars = '★'.repeat(Math.round(value)) + '☆'.repeat(5 - Math.round(value));
    replaceChildren(byId('productRating'), [
        h('span', { class: 'stars', 'aria-hidden': 'true', text: stars }),
        h('strong', { text: value.toFixed(1) }),
        h('a', { href: '#', text: `${reviews} reviews` }),
    ]);
}

function details(product) {
    const rows = [
        ['Article number', product.id],
        ['Type', product.category],
        ['Group', product.productGroup],
        ['Colour', product.colour],
        ['Department', product.department],
    ].filter(([, value]) => value);
    replaceChildren(byId('detailsList'), rows.flatMap(([term, value]) => [h('dt', { text: term }), h('dd', { text: value })]));
}

/** @param {ReturnType<import('../domain/product.js').productFromDetail>} product */
export function renderProduct(product) {
    document.title = `${product.name} - Vale Mart`;
    breadcrumb(product);
    const image = byId('mainImage');
    image.src = product.imageUrl;
    image.alt = product.name;
    byId('productType').textContent = product.category;
    byId('productName').textContent = product.name;
    byId('productPrice').textContent = formatPrice(product.price);
    rating(product);
    byId('colourName').textContent = product.colour;
    byId('colourSwatch').style.background = swatchColour(product.colour);
    byId('colourSwatch').title = product.colour;
    byId('productDescription').textContent = product.description || 'No description.';
    details(product);
    byId('productDetail').removeAttribute('aria-busy');
}
