/**
 * API errors.
 *
 * The API answers every failure with one shape:
 *   {"error": {"code", "message", "request_id", "retryable", "details"?}}
 * `ApiError` carries those fields, so the UI can show `message` and support can find
 * the request in the server log by `requestId`.
 */

export class ApiError extends Error {
    /**
     * @param {object} fields
     * @param {string} fields.code       Stable machine-readable code (e.g. `IMAGE_TOO_LARGE`).
     * @param {string} fields.message    User-facing message.
     * @param {number} fields.status     HTTP status (0 when the request never got an answer).
     * @param {string|null} [fields.requestId]
     * @param {boolean} [fields.retryable]
     */
    constructor({ code, message, status, requestId = null, retryable = false }) {
        super(message);
        this.name = 'ApiError';
        this.code = code;
        this.status = status;
        this.requestId = requestId;
        this.retryable = retryable;
    }
}

/**
 * Build an `ApiError` from an error response.
 *
 * @param {number} status HTTP status.
 * @param {unknown} body Parsed JSON body, or null when it was not JSON.
 * @returns {ApiError}
 */
export function errorFromResponse(status, body) {
    const error = body && typeof body === 'object' ? body.error : null;
    if (error && typeof error.message === 'string') {
        return new ApiError({
            code: error.code || `HTTP_${status}`,
            message: error.message,
            status,
            requestId: error.request_id ?? null,
            retryable: Boolean(error.retryable),
        });
    }
    return new ApiError({
        code: `HTTP_${status}`,
        message: status >= 500 ? 'The server had a problem. Please try again.' : 'The request failed.',
        status,
        retryable: status >= 500,
    });
}

/** Error for a request that got no answer (server down, network lost). */
export function networkError() {
    return new ApiError({
        code: 'NETWORK_ERROR',
        message: 'Cannot reach the Vale Mart server. Check your connection and try again.',
        status: 0,
        retryable: true,
    });
}
