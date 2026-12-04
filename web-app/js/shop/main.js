/**
 * Shop page entry point: builds the dependencies once and wires the modules together.
 */

import { createApiClient } from '../api/client.js';
import { createHttp } from '../api/http.js';
import { API_BASE } from '../config.js';
import { setupCollapsibles } from '../ui/collapsible.js';
import { byId } from '../ui/dom.js';
import { createLoading } from '../ui/loading.js';
import { createToast } from '../ui/toast.js';
import { setupCategoryFilter } from './category-filter.js';
import { setupDepartments } from './departments.js';
import { setupImageUpload } from './image-upload.js';
import { setupResultsView } from './results-view.js';
import { createSearchController } from './search-controller.js';
import { setupSearchForm } from './search-form.js';
import { createStore, initialState } from './store.js';

const api = createApiClient(createHttp(API_BASE));
const store = createStore(initialState());
const toast = createToast(byId('toast'));
const controller = createSearchController({
    store,
    api,
    apiBase: API_BASE,
    loading: createLoading(byId('loadingOverlay')),
    toast,
});

setupCollapsibles();
setupImageUpload(store, toast);
setupSearchForm(store, controller.search);
setupCategoryFilter(store);
setupResultsView(store);
setupDepartments(store, api, controller.repeat);

store.set({}); // first render
