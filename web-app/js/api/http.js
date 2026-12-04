/**
 * Minimal JSON-over-HTTP transport. Knows URLs, methods and the error shape; nothing
 * about endpoints (see `client.js`).
 */

import { errorFromResponse, networkError } from './errors.js';

/**
 * @param {string} baseUrl API base, without a trailing slash.
 * @param {typeof fetch} [fetchImpl] Injected in tests.
 */
export function createHttp(baseUrl, fetchImpl = (...args) => fetch(...args)) {
    async function request(path, init = {}) {
        let response;
        try {
            response = await fetchImpl(`${baseUrl}${path}`, {
                ...init,
                headers: { Accept: 'application/json', ...(init.headers || {}) },
            });
        } catch {
            throw networkError();
        }
        const body = await response.json().catch(() => null);
        if (!response.ok) throw errorFromResponse(response.status, body);
        return body;
    }

    return {
        /** GET with optional query parameters (undefined, null and '' are left out). */
        get(path, params = {}) {
            const query = new URLSearchParams(
                Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== ''),
            ).toString();
            return request(query ? `${path}?${query}` : path);
        },
        /** POST a JSON body. */
        postJson(path, body) {
            return request(path, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(body),
            });
        },
        /** POST multipart form data (the browser sets the boundary header). */
        postForm(path, formData) {
            return request(path, { method: 'POST', body: formData });
        },
    };
}
