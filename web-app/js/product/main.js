/**
 * Product page entry point: `product.html?id=<10-digit article ID>`.
 */

import { createApiClient } from '../api/client.js';
import { createHttp } from '../api/http.js';
import { API_BASE } from '../config.js';
import { productFromDetail } from '../domain/product.js';
import { byId } from '../ui/dom.js';
import { setupBagCounter } from '../ui/header.js';
import { createSaved } from '../ui/saved.js';
import { createToast, errorMessage } from '../ui/toast.js';
import { renderProduct } from './product-view.js';
import { setupPurchase } from './purchase.js';
import { loadRecommendations } from './recommendations.js';

const api = createApiClient(createHttp(API_BASE));
const toast = createToast(byId('toast'));
const saved = createSaved();
setupBagCounter(saved);

function showNotFound(message) {
    byId('productDetail').hidden = true;
    byId('breadcrumbTitle').textContent = 'Not found';
    const box = byId('productError');
    box.querySelector('.product-error-text').textContent = message;
    box.hidden = false;
}

async function main() {
    const productId = new URLSearchParams(window.location.search).get('id');
    if (!productId) {
        window.location.replace('index.html');
        return;
    }
    let product;
    try {
        product = productFromDetail(await api.getProduct(productId), API_BASE);
    } catch (error) {
        showNotFound(errorMessage(error));
        return;
    }
    renderProduct(product);
    setupPurchase(product, saved, toast);
    await loadRecommendations({ api, apiBase: API_BASE, saved }, product.id);
}

main();
