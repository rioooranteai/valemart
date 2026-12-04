/**
 * API payloads → the product view model used by every page.
 *
 * Pages never read API field names directly; if the API renames a field, only this
 * module changes.
 */

import { demoPrice } from './pricing.js';

/**
 * @typedef {object} Product
 * @property {string} id          10-digit article ID.
 * @property {string} code        7-digit design code.
 * @property {string} name
 * @property {string} category    Product type, e.g. `Hoodie`.
 * @property {string} colour
 * @property {string} department  H&M index group, e.g. `Menswear`.
 * @property {string} imageUrl
 * @property {number} price       Demo price (see pricing.js).
 * @property {number|null} score  Ordering score within one result list; null outside a search.
 * @property {string[]} sources   `image` and/or `text`; empty outside a search.
 */

/**
 * Resolve an API path (`/api/v1/images/…`) against the API origin.
 * @param {string} path
 * @param {string} apiBase e.g. `/api/v1` or `https://api.example.com/api/v1`.
 */
export function resolveUrl(path, apiBase) {
    if (/^https?:\/\//.test(path) || !/^https?:\/\//.test(apiBase)) return path;
    return new URL(path, apiBase).toString();
}

/**
 * @param {object} card `ProductCard` from the API.
 * @param {string} apiBase
 * @returns {Product}
 */
export function productFromCard(card, apiBase) {
    return {
        id: card.product_id,
        code: card.product_code,
        name: card.name || `Product ${card.product_id}`,
        category: card.category || '',
        colour: card.colour || '',
        department: card.department || '',
        imageUrl: resolveUrl(card.image_url, apiBase),
        price: demoPrice(card.product_code || card.product_id.slice(0, 7)),
        score: null,
        sources: [],
    };
}

/**
 * @param {object} hit `SearchHitOut` from the API.
 * @param {string} apiBase
 * @returns {Product}
 */
export function productFromHit(hit, apiBase) {
    return { ...productFromCard(hit.product, apiBase), score: hit.score, sources: hit.sources || [] };
}

/**
 * @param {object} detail `ProductDetail` from the API.
 * @param {string} apiBase
 * @returns {Product & {description: string, productGroup: string, hasImage: boolean}}
 */
export function productFromDetail(detail, apiBase) {
    return {
        ...productFromCard(detail, apiBase),
        description: detail.description || '',
        productGroup: detail.product_group || '',
        hasImage: Boolean(detail.has_image),
    };
}

/** Link to a product page. */
export function productHref(productId) {
    return `product.html?id=${encodeURIComponent(productId)}`;
}
