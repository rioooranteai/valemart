/**
 * Demo prices.
 *
 * The H&M dataset has no list prices, but a shop page needs one. Each product gets a
 * stable price derived from its product code, so every colourway of a design costs the
 * same and a product always shows the same price. This is display data only: never
 * send it to the API or treat it as real.
 */

const MIN_PRICE = 9.99;
const STEPS = 18; // 9.99 .. 94.99 in steps of 5

/** 32-bit FNV-1a hash of a string. */
export function hash(text) {
    let h = 0x811c9dc5;
    for (let i = 0; i < text.length; i += 1) {
        h ^= text.charCodeAt(i);
        h = Math.imul(h, 0x01000193) >>> 0;
    }
    return h;
}

/**
 * @param {string} productCode 7-digit design code.
 * @returns {number} Price in euros.
 */
export function demoPrice(productCode) {
    return Number((MIN_PRICE + (hash(productCode) % STEPS) * 5).toFixed(2));
}

/** `€ 24.99` */
export function formatPrice(price) {
    return `€ ${price.toFixed(2)}`;
}
