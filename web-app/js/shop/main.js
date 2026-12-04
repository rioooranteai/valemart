/**
 * Shop page entry point: builds the dependencies once and wires the modules together.
 */

import { createApiClient } from '../api/client.js';
import { createHttp } from '../api/http.js';
import { API_BASE } from '../config.js';
import { byId } from '../ui/dom.js';
import { setupBagCounter } from '../ui/header.js';
import { createSaved } from '../ui/saved.js';
import { createToast } from '../ui/toast.js';
import { createActions } from './actions.js';
import { createController } from './controller.js';
import { setupDepartmentsNav } from './departments-nav.js';
import { setupFilterDrawer } from './filter-drawer.js';
import { setupHybridPanel } from './hybrid-panel.js';
import { setupPhotoInput } from './photo-input.js';
import { setupResultsGrid, visibleProducts } from './results-grid.js';
import { setupResultsHeader } from './results-header.js';
import { setupSearchBar } from './search-bar.js';
import { createStore, initialState } from './store.js';
import { readUrl, setupUrlSync } from './url-state.js';

const api = createApiClient(createHttp(API_BASE));
const toast = createToast(byId('toast'));
const saved = createSaved();
const { query, department } = readUrl(window.location.search);
const store = createStore({
    ...initialState(),
    query,
    department,
    submitted: query ? { image: null, query } : null,
});
const reload = createController({ store, api, apiBase: API_BASE, toast });
const actions = createActions(store, reload, setupUrlSync(store, reload));

setupBagCounter(saved);
setupSearchBar(store, actions);
setupPhotoInput(store, actions, toast);
setupHybridPanel(store, actions);
setupDepartmentsNav(store, actions);
setupFilterDrawer(store, actions);
setupResultsHeader(store, (state) => visibleProducts(state).length);
setupResultsGrid(store, saved);

reload();
