/**
 * The product details panel.
 */

import { formatPrice } from '../domain/pricing.js';
import { byId, setVisible } from '../ui/dom.js';

const META_ROWS = [
    ['metaCategory', (p) => p.category],
    ['metaColour', (p) => p.colour],
    ['metaDepartment', (p) => p.department],
    ['metaGroup', (p) => p.productGroup],
    ['metaArticle', (p) => p.id],
];

/**
 * @param {ReturnType<import('../domain/product.js').productFromDetail>} product
 */
export function renderProduct(product) {
    document.title = `${product.name} - Vale Mart`;
    byId('breadcrumbTitle').textContent = product.name;
    byId('detailCategory').textContent = product.category;
    byId('detailTitle').textContent = product.name;
    byId('detailPrice').textContent = formatPrice(product.price);
    byId('detailDescription').textContent = product.description || 'No description available.';
    for (const [id, read] of META_ROWS) byId(id).textContent = read(product) || '–';

    const image = byId('mainImage');
    const placeholder = byId('imagePlaceholder');
    const showPlaceholder = () => {
        setVisible(image, false);
        setVisible(placeholder, true);
    };
    if (product.hasImage) {
        image.addEventListener('error', showPlaceholder, { once: true });
        image.src = product.imageUrl;
        image.alt = product.name;
    } else {
        showPlaceholder();
    }

    setVisible(byId('productSkeleton'), false);
    setVisible(byId('productDetail'), true);
}

/**
 * Demo-only buttons (the shop has no cart).
 * @param {(message: string, type?: string) => void} toast
 * @param {string} productName
 */
export function setupActions(toast, productName) {
    byId('btnAddCart').addEventListener('click', () => toast(`${productName} added to the bag (demo).`, 'success'));
    const wishlist = byId('btnWishlist');
    wishlist.addEventListener('click', () => {
        const active = wishlist.classList.toggle('active');
        wishlist.setAttribute('aria-pressed', String(active));
        wishlist.querySelector('i').className = active ? 'fas fa-heart' : 'far fa-heart';
    });
}
