/**
 * Product card, shared by the result grid and the recommendation rows.
 */

import { formatPrice } from '../domain/pricing.js';
import { productHref } from '../domain/product.js';
import { h } from './dom.js';

function imagePlaceholder() {
    return h('div', { class: 'product-image-placeholder' }, [
        h('i', { class: 'fas fa-image', 'aria-hidden': 'true' }),
        h('span', { text: 'Image unavailable' }),
    ]);
}

function productImage(product) {
    const image = h('img', {
        src: product.imageUrl,
        alt: product.name,
        class: 'product-image',
        loading: 'lazy',
        decoding: 'async',
    });
    image.addEventListener('error', () => image.replaceWith(imagePlaceholder()), { once: true });
    return image;
}

/**
 * @param {import('../domain/product.js').Product} product
 * @returns {HTMLElement} A link to the product page.
 */
export function productCard(product) {
    return h('a', { class: 'product-card', href: productHref(product.id), dataset: { productId: product.id } }, [
        h('div', { class: 'product-image-container' }, [productImage(product)]),
        h('div', { class: 'product-info' }, [
            h('p', { class: 'product-card-category', text: product.category }),
            h('h3', { class: 'product-title', text: product.name }),
            h('p', { class: 'product-colour', text: product.colour }),
            h('div', { class: 'product-price', text: formatPrice(product.price) }),
        ]),
    ]);
}
