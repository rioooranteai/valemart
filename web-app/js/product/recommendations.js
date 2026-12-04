/**
 * The two rows under a product, both from the product's stored vectors (no model runs):
 *   - "Looks like this":   image index (SigLIP 2)
 *   - "You may also like": text index (BGE-M3)
 * The API leaves out the product and its other colourways. The rows load independently;
 * one failing hides that row only.
 */

import { RECOMMENDATION_COUNT } from '../config.js';
import { productFromHit } from '../domain/product.js';
import { byId, replaceChildren, setVisible } from '../ui/dom.js';
import { productCard } from '../ui/product-card.js';

const ROWS = Object.freeze([
    { source: 'image', section: 'recImage', grid: 'recImageGrid' },
    { source: 'text', section: 'recText', grid: 'recTextGrid' },
]);

/**
 * @param {object} deps
 * @param {ReturnType<import('../api/client.js').createApiClient>} deps.api
 * @param {string} deps.apiBase
 * @param {ReturnType<import('../ui/saved.js').createSaved>} deps.saved
 * @param {string} productId
 */
export function loadRecommendations({ api, apiBase, saved }, productId) {
    return Promise.all(ROWS.map(async ({ source, section, grid }) => {
        let products = [];
        try {
            const response = await api.getRecommendations(productId, source, RECOMMENDATION_COUNT);
            products = response.results.map((hit) => productFromHit(hit, apiBase));
        } catch {
            // A missing row is better than an error over a working product page.
        }
        replaceChildren(byId(grid), products.map((p) => productCard(p, { saved })));
        setVisible(byId(section), products.length > 0);
    }));
}
