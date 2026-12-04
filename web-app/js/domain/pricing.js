/**
 * Demo prices.
 *
 * The H&M dataset has no list prices, but a shop page needs one. Each design gets a
 * stable whole-dollar price derived from its product code, so every colourway of a design
 * costs the same and a product always shows the same price. Display data only: never
 * send it to the API or treat it as real.
 */

const MIN_PRICE = 20;
const RANGE = 76; // $20 .. $95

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
 * @returns {number} Price in dollars.
 */
export function demoPrice(productCode) {
    return MIN_PRICE + (hash(productCode) % RANGE);
}

/** `$24.00` */
export function formatPrice(price) {
    return `$${price.toFixed(2)}`;
}
