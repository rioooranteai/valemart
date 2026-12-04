/**
 * The two rows under a product:
 *   - "Looks similar": the API's visual recommendations (the product's stored photo vector).
 *   - "Related by description": a words search with the product's name and type.
 * The rows load independently; one failing hides that row only.
 */

import { RECOMMENDATION_COUNT } from '../config.js';
import { productFromHit } from '../domain/product.js';
import { byId, replaceChildren, setVisible } from '../ui/dom.js';
import { productCard } from '../ui/product-card.js';

/**
 * Drop the product itself and duplicates; keep at most `limit`.
 * @param {import('../domain/product.js').Product[]} products
 * @param {Set<string>} exclude Product IDs not to show.
 * @param {number} limit
 */
export function pickOthers(products, exclude, limit) {
    const seen = new Set(exclude);
    const picked = [];
    for (const product of products) {
        if (seen.has(product.id)) continue;
        seen.add(product.id);
        picked.push(product);
        if (picked.length === limit) break;
    }
    return picked;
}

function fillRow(blockId, gridId, products) {
    setVisible(byId(blockId), products.length > 0);
    replaceChildren(byId(gridId), products.map(productCard));
}

/**
 * @param {object} deps
 * @param {ReturnType<import('../api/client.js').createApiClient>} deps.api
 * @param {string} deps.apiBase
 * @param {ReturnType<import('../domain/product.js').productFromDetail>} product
 */
export async function loadRecommendations({ api, apiBase }, product) {
    const skeleton = byId('recSkeleton');
    setVisible(skeleton, true);

    const [visual, related] = await Promise.allSettled([
        api.getRecommendations(product.id, RECOMMENDATION_COUNT),
        api.searchText({
            query: `${product.name} ${product.category}`.trim(),
            topK: RECOMMENDATION_COUNT * 2,
        }),
    ]);
    const toProducts = (outcome) => (outcome.status === 'fulfilled'
        ? outcome.value.results.map((hit) => productFromHit(hit, apiBase))
        : []);

    const looksSimilar = pickOthers(toProducts(visual), new Set([product.id]), RECOMMENDATION_COUNT);
    // Avoid showing the same product in both rows.
    const shown = new Set([product.id, ...looksSimilar.map((p) => p.id)]);
    const relatedProducts = pickOthers(toProducts(related), shown, RECOMMENDATION_COUNT);

    setVisible(skeleton, false);
    fillRow('recImageBlock', 'recImageGrid', looksSimilar);
    fillRow('recTextBlock', 'recTextGrid', relatedProducts);
    setVisible(byId('recommendationsSection'), looksSimilar.length + relatedProducts.length > 0);
}
