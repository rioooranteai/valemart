/**
 * Size choice, "Add to bag" and the favourite heart (a demo: kept in the browser).
 */

import { sizesFor } from '../domain/demo-details.js';
import { byId, h, replaceChildren } from '../ui/dom.js';

/**
 * @param {ReturnType<import('../domain/product.js').productFromDetail>} product
 * @param {ReturnType<import('../ui/saved.js').createSaved>} saved
 * @param {(message: string, type?: string) => void} toast
 */
export function setupPurchase(product, saved, toast) {
    const sizes = sizesFor(product.productGroup);
    let chosen = sizes.length === 1 ? sizes[0] : null;

    const buttons = sizes.map((size) => h('button', {
        type: 'button', class: 'size', role: 'radio', text: size,
        onClick: () => { chosen = size; draw(); },
    }));
    replaceChildren(byId('sizes'), buttons);
    const draw = () => buttons.forEach((b) => b.setAttribute('aria-checked', String(b.textContent === chosen)));
    draw();

    byId('addToBag').addEventListener('click', () => {
        if (!chosen) {
            toast('Choose a size first.', 'info');
            return;
        }
        saved.addToBag(product.id, chosen);
        toast(`${product.name} (${chosen}) added to your bag.`, 'success');
    });

    const heart = byId('favouriteButton');
    const drawHeart = () => heart.setAttribute('aria-pressed', String(saved.isFavourite(product.id)));
    heart.addEventListener('click', () => {
        const on = saved.toggleFavourite(product.id);
        toast(on ? 'Added to favourites.' : 'Removed from favourites.', 'success');
        drawHeart();
    });
    drawHeart();
}
