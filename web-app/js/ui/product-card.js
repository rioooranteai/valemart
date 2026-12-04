/**
 * Product card, shared by the result grid and the recommendation rows.
 */

import { swatchColour } from '../domain/colours.js';
import { formatPrice } from '../domain/pricing.js';
import { productHref } from '../domain/product.js';
import { h } from './dom.js';

function photo(product) {
    const image = h('img', { src: product.imageUrl, alt: product.name, loading: 'lazy', decoding: 'async' });
    image.addEventListener('error', () => {
        image.replaceWith(h('span', { class: 'placeholder', text: 'Image unavailable' }));
    }, { once: true });
    return image;
}

function heart(product, saved) {
    const button = h('button', { type: 'button', class: 'card-heart', 'aria-label': `Favourite ${product.name}` }, [
        h('i', { class: 'fa-regular fa-heart', 'aria-hidden': 'true' }),
    ]);
    const draw = () => button.setAttribute('aria-pressed', String(saved.isFavourite(product.id)));
    button.addEventListener('click', (event) => {
        event.preventDefault(); // the card is a link; the heart is not
        saved.toggleFavourite(product.id);
        draw();
    });
    draw();
    return button;
}

/**
 * @param {import('../domain/product.js').Product} product
 * @param {object} options
 * @param {ReturnType<import('./saved.js').createSaved>} options.saved
 * @param {boolean} [options.bestMatch] Show the "Best match" badge.
 * @returns {HTMLElement} A link to the product page.
 */
export function productCard(product, { saved, bestMatch = false }) {
    return h('a', { class: 'product-card', href: productHref(product.id), dataset: { productId: product.id } }, [
        h('div', { class: 'card-photo' }, [
            photo(product),
            bestMatch && h('span', { class: 'badge-best', text: 'Best match' }),
            heart(product, saved),
        ]),
        h('div', { class: 'card-info' }, [
            h('p', { class: 'card-name', text: product.name }),
            h('p', { class: 'card-price', text: formatPrice(product.price) }),
            product.colour && h('p', { class: 'card-colour' }, [
                h('span', { class: 'colour-dot', style: `background:${swatchColour(product.colour)}` }),
                product.colour,
            ]),
        ]),
    ]);
}
