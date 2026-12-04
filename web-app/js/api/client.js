/**
 * The Vale Mart API, one function per endpoint. Returns raw API payloads; turning them
 * into view models is `domain/product.js`'s job.
 */

/**
 * Append the optional search filters to a form.
 * @param {FormData} form
 * @param {{department?: string, category?: string}} filters
 */
function appendFilters(form, { department, category } = {}) {
    if (department) form.append('department', department);
    if (category) form.append('category', category);
}

/** @param {ReturnType<import('./http.js').createHttp>} http */
export function createApiClient(http) {
    return {
        /** POST /search/text */
        searchText({ query, topK, department, category }) {
            return http.postJson('/search/text', {
                query,
                top_k: topK,
                department: department || null,
                category: category || null,
            });
        },

        /** POST /search/image (multipart) */
        searchImage({ image, topK, department, category }) {
            const form = new FormData();
            form.append('file', image);
            form.append('top_k', String(topK));
            appendFilters(form, { department, category });
            return http.postForm('/search/image', form);
        },

        /** POST /search/hybrid (multipart) */
        searchHybrid({ image, query, imageWeight, topK, department, category }) {
            const form = new FormData();
            form.append('file', image);
            form.append('query', query);
            form.append('image_weight', String(imageWeight));
            form.append('top_k', String(topK));
            appendFilters(form, { department, category });
            return http.postForm('/search/hybrid', form);
        },

        /** GET /products/{id} */
        getProduct(productId) {
            return http.get(`/products/${encodeURIComponent(productId)}`);
        },

        /** GET /products/{id}/recommendations */
        getRecommendations(productId, topK) {
            return http.get(`/products/${encodeURIComponent(productId)}/recommendations`, { top_k: topK });
        },

        /** GET /departments */
        getDepartments() {
            return http.get('/departments');
        },
    };
}
