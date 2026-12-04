/**
 * Swatch colours for the H&M `colour_group_name` values, for the dot on a product card
 * and the swatch on the product page.
 */

const BASE = {
    black: '#111111', white: '#f7f7f5', grey: '#9a9a9a', beige: '#d9c7a7', brown: '#7b5a3c',
    blue: '#3b5bab', turquoise: '#2bb3b1', green: '#4f7a3a', khaki: '#8a8a5a', yellow: '#f0c419',
    orange: '#e8833a', red: '#c8302c', pink: '#e98fb0', purple: '#7d4f9e', lilac: '#b79ad6',
    gold: '#c9a646', silver: '#c0c0c0', bronze: '#a5713c', copper: '#b8733a', transparent: '#ececec',
};

const EXACT = {
    'off white': '#f1ede4', 'greenish khaki': '#7f7d4e', 'yellowish brown': '#9c6b30',
    'yellowish green': '#9bb53a', 'greyish beige': '#bdb4a3', 'dark beige': '#b9a27d',
    'light beige': '#ece2cf', 'dark blue': '#1f2f5c', 'light blue': '#9fc3e6', 'dark green': '#2f4a2a',
    'light pink': '#f4c6d2', 'dark red': '#7d1d1f', 'lilac purple': '#b79ad6',
};

function shade(hex, amount) {
    const n = parseInt(hex.slice(1), 16);
    const channel = (shift) => Math.max(0, Math.min(255, ((n >> shift) & 255) + amount));
    return `#${[16, 8, 0].map((s) => channel(s).toString(16).padStart(2, '0')).join('')}`;
}

/**
 * @param {string} name e.g. `Dark Blue`, `Yellowish Brown`, `Other Pink`.
 * @returns {string} A CSS colour; neutral grey when the name is unknown.
 */
export function swatchColour(name) {
    const key = (name || '').trim().toLowerCase();
    if (EXACT[key]) return EXACT[key];
    const words = key.split(/\s+/);
    const base = BASE[words.at(-1)] || BASE[words.find((w) => BASE[w])];
    if (!base) return '#cfcfcf';
    if (words[0] === 'dark') return shade(base, -60);
    if (words[0] === 'light') return shade(base, 70);
    return base;
}
