/**
 * Demo product-page details the catalogue does not have: rating, review count, sizes.
 * Stable per design (derived from the product code, like the demo price).
 */

import { hash } from './pricing.js';

/**
 * @param {string} productCode
 * @returns {{rating: number, reviews: number}} Rating 3.8 to 4.9; 12 to 411 reviews.
 */
export function demoRating(productCode) {
    const h = hash(`rating:${productCode}`);
    return { rating: 3.8 + (h % 12) / 10, reviews: 12 + (h >>> 8) % 400 };
}

const CLOTHING = Object.freeze(['XS', 'S', 'M', 'L', 'XL']);
const SHOES = Object.freeze(['37', '38', '39', '40', '41']);
const ONE_SIZE = Object.freeze(['One size']);

/**
 * Sizes offered for a product group (H&M `product_group_name`).
 * @param {string} productGroup e.g. `Garment Upper body`, `Shoes`, `Accessories`.
 */
export function sizesFor(productGroup) {
    if (productGroup === 'Shoes') return SHOES;
    if (/^(Garment|Underwear|Swimwear|Nightwear|Socks)/.test(productGroup)) return CLOTHING;
    return ONE_SIZE;
}
