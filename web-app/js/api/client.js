/**
 * The Vale Mart API, one function per endpoint. Returns raw API payloads; turning them
 * into view models is `domain/product.js`'s job.
 */

/**
 * Append the optional fields that are set (skips undefined, null and '').
 * @param {FormData} form
 * @param {Record<string, unknown>} fields
 */
function appendSet(form, fields) {
    for (const [name, value] of Object.entries(fields)) {
        if (value !== undefined && value !== null && value !== '') form.append(name, String(value));
    }
}

/** @param {ReturnType<import('./http.js').createHttp>} http */
export function createApiClient(http) {
    return {
        /** POST /search/text: words; top 50 candidates, reranked unless `rerank` is false. */
        searchText({ query, topK, department, category, rerank = true }) {
            return http.postJson('/search/text', {
                query,
                top_k: topK,
                department: department || null,
                category: category || null,
                rerank,
            });
        },

        /** POST /search/image (multipart): a photo; with `textQuery`, photo and words. */
        searchImage({ image, textQuery, imageWeight, rerank, topK, department, category }) {
            const form = new FormData();
            form.append('file', image);
            const words = textQuery?.trim();
            appendSet(form, {
                text_query: words,
                image_weight: words ? imageWeight : undefined,
                rerank: words ? rerank : undefined,
                top_k: topK,
                department,
                category,
            });
            return http.postForm('/search/image', form);
        },

        /** GET /products: "New in", newest designs first. */
        getNewIn({ department, limit }) {
            return http.get('/products', { department, limit });
        },

        /** GET /products/{id} */
        getProduct(productId) {
            return http.get(`/products/${encodeURIComponent(productId)}`);
        },

        /** GET /products/{id}/recommendations: `image` "Looks like this", `text` "You may also like". */
        getRecommendations(productId, source, topK) {
            return http.get(`/products/${encodeURIComponent(productId)}/recommendations`, { source, top_k: topK });
        },
    };
}
