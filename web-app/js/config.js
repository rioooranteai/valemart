/**
 * Web app configuration.
 *
 * The API base defaults to the same origin (the FastAPI app serves this folder at `/`).
 * To use an API on another host, set it in the page:
 *   <meta name="valemart-api" content="https://api.example.com/api/v1">
 */

const meta = typeof document !== 'undefined'
    ? document.querySelector('meta[name="valemart-api"]')
    : null;

/** Base URL of the Vale Mart API (no trailing slash). */
export const API_BASE = (meta?.content || '/api/v1').replace(/\/$/, '');

/** Results per search. */
export const SEARCH_TOP_K = 24;

/** Products per recommendation row on the product page. */
export const RECOMMENDATION_COUNT = 6;

/** Default weight of the photo in a photo + words search (the API default too). */
export const DEFAULT_IMAGE_WEIGHT = 0.7;

/** Upload limits, mirrored from the API so the user hears about them before uploading. */
export const UPLOAD_LIMITS = Object.freeze({
    maxBytes: 10 * 1024 * 1024,
    types: Object.freeze(['image/jpeg', 'image/png', 'image/webp']),
});
